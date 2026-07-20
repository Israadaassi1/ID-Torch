"""Deployment lifecycle (FR-13.1/13.4/13.5): create, redeploy, rollback,
stop, and endpoint keys."""

import hashlib
import re
import secrets
import uuid
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.errors import ApiError
from studio_api.events.service import emit
from studio_api.jobs.service import enqueue_job
from studio_api.models import (
    ActorType,
    Deployment,
    DeploymentBuild,
    DeployStatus,
    EndpointKey,
    RegistryVersion,
)

ENDPOINT_KEY_PREFIX = "pse_"


def _now() -> datetime:
    return datetime.now(UTC)


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:60]
    return slug or "endpoint"


async def create_deployment(
    session: AsyncSession,
    project_id: uuid.UUID,
    actor_id: uuid.UUID,
    registry_version: RegistryVersion,
    name: str,
) -> Deployment:
    base = _slugify(name)
    slug = f"{base}-{secrets.token_hex(3)}"
    deployment = Deployment(
        project_id=project_id,
        registry_version_id=registry_version.id,
        slug=slug,
        status=DeployStatus.building,
    )
    session.add(deployment)
    await session.commit()
    await session.refresh(deployment)
    await _start_build(session, deployment, registry_version.id, actor_id)
    await emit(
        session,
        event="deployment.created",
        project_id=project_id,
        payload={"deployment_id": str(deployment.id), "slug": slug},
        actor_type=ActorType.user,
        actor_id=actor_id,
    )
    # In eager mode the build already ran in another session and committed
    # a new status; refresh so the response reflects it (no-op in prod, where
    # the build is still in flight and the row correctly reads "building").
    await session.refresh(deployment)
    return deployment


async def redeploy(
    session: AsyncSession,
    deployment: Deployment,
    registry_version: RegistryVersion,
    actor_id: uuid.UUID,
) -> DeploymentBuild:
    """Deploy a new version. The old build keeps serving until the new one
    is healthy (blue/green — the build job performs the cutover)."""
    deployment.registry_version_id = registry_version.id
    deployment.status = DeployStatus.deploying
    session.add(deployment)
    await session.commit()
    return await _start_build(session, deployment, registry_version.id, actor_id)


async def _start_build(
    session: AsyncSession,
    deployment: Deployment,
    registry_version_id: uuid.UUID,
    actor_id: uuid.UUID,
) -> DeploymentBuild:
    build = DeploymentBuild(
        deployment_id=deployment.id, registry_version_id=registry_version_id
    )
    session.add(build)
    await session.commit()
    await session.refresh(build)
    await enqueue_job(
        session,
        "build.deployment",
        {"build_id": str(build.id)},
        project_id=deployment.project_id,
        created_by=actor_id,
    )
    return build


async def rollback(
    session: AsyncSession, deployment: Deployment, actor_id: uuid.UUID
) -> Deployment:
    """Instant rollback: swap active/previous build ids (FR-13.5)."""
    if deployment.previous_build_id is None:
        raise ApiError("resource.conflict", "No previous build to roll back to.", 409)
    current = deployment.active_build_id
    deployment.active_build_id = deployment.previous_build_id
    deployment.previous_build_id = current
    deployment.status = DeployStatus.healthy
    # Point the deployment's registry_version back at the rolled-to build's.
    rolled_to = await session.get(DeploymentBuild, deployment.active_build_id)
    if rolled_to is not None:
        deployment.registry_version_id = rolled_to.registry_version_id
    session.add(deployment)
    await session.commit()
    await session.refresh(deployment)
    await emit(
        session,
        event="deployment.status_changed",
        project_id=deployment.project_id,
        payload={"deployment_id": str(deployment.id), "status": "rolled_back"},
        actor_type=ActorType.user,
        actor_id=actor_id,
    )
    return deployment


async def stop(session: AsyncSession, deployment: Deployment) -> Deployment:
    deployment.status = DeployStatus.stopped
    session.add(deployment)
    await session.commit()
    await session.refresh(deployment)
    return deployment


async def create_endpoint_key(
    session: AsyncSession, deployment: Deployment, name: str
) -> tuple[EndpointKey, str]:
    plain = ENDPOINT_KEY_PREFIX + secrets.token_urlsafe(32)
    key = EndpointKey(
        deployment_id=deployment.id,
        name=name.strip(),
        key_hash=hashlib.sha256(plain.encode()).hexdigest(),
    )
    session.add(key)
    await session.commit()
    await session.refresh(key)
    return key, plain


async def authenticate_endpoint(
    session: AsyncSession, deployment_id: uuid.UUID, presented: str
) -> bool:
    key_hash = hashlib.sha256(presented.encode()).hexdigest()
    key = await session.scalar(
        select(EndpointKey).where(
            EndpointKey.deployment_id == deployment_id,
            EndpointKey.key_hash == key_hash,
            EndpointKey.revoked_at.is_(None),
        )
    )
    return key is not None
