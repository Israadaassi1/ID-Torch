"""Deployment lifecycle (FR-13.1/13.4/13.5): create, redeploy, rollback,
stop, and endpoint keys."""

import hashlib
import re
import secrets
import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.audit.service import audit
from studio_api.errors import ApiError
from studio_api.events.service import emit
from studio_api.jobs.service import enqueue_job
from studio_api.models import (
    ActorType,
    BuildStatus,
    Deployment,
    DeploymentBuild,
    DeployStatus,
    EndpointKey,
    RegistryVersion,
)

ENDPOINT_KEY_PREFIX = "pse_"

# The endpoint answers predictions (given an active build). "deploying" is a
# redeploy whose old build serves until the new one is activated.
SERVING_STATUSES = (DeployStatus.healthy, DeployStatus.deploying)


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
    await audit(
        session,
        "deployment.created",
        actor_id=actor_id,
        target=f"deployment:{deployment.id}",
        payload={"slug": slug, "registry_version_id": str(registry_version.id)},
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
    """Deploy a new version. A serving endpoint goes to `deploying`, in which
    the old build keeps serving until the new one is activated (blue/green: the
    build job performs the cutover). One that was not serving goes to
    `building`, so a redeploy doesn't switch a stopped endpoint back on early.

    registry_version_id stays on the serving version until the build job
    activates the new one."""
    # Locked until the build exists, so a stop or rollback can't fall between.
    await session.refresh(deployment, with_for_update=True)
    serving = (
        deployment.active_build_id is not None and deployment.status in SERVING_STATUSES
    )
    deployment.status = DeployStatus.deploying if serving else DeployStatus.building
    # Which build is newer is decided by created_at, and the database clock can
    # step backwards: this one is made later than all the others, under the lock.
    created_at = await session.scalar(
        select(
            func.greatest(
                func.now(),
                func.max(DeploymentBuild.created_at) + timedelta(microseconds=1),
            )
        ).where(DeploymentBuild.deployment_id == deployment.id)
    )
    build = DeploymentBuild(
        deployment_id=deployment.id,
        registry_version_id=registry_version.id,
        created_at=created_at,
    )
    session.add_all([deployment, build])
    await session.commit()
    await audit(
        session,
        "deployment.redeployed",
        actor_id=actor_id,
        target=f"deployment:{deployment.id}",
        payload={"registry_version_id": str(registry_version.id)},
    )
    await _enqueue_build(session, deployment, build, actor_id)
    return build


async def _start_build(
    session: AsyncSession,
    deployment: Deployment,
    registry_version_id: uuid.UUID,
    actor_id: uuid.UUID,
) -> DeploymentBuild:
    build = DeploymentBuild(deployment_id=deployment.id, registry_version_id=registry_version_id)
    session.add(build)
    await session.commit()
    await _enqueue_build(session, deployment, build, actor_id)
    return build


async def _enqueue_build(
    session: AsyncSession,
    deployment: Deployment,
    build: DeploymentBuild,
    actor_id: uuid.UUID,
) -> None:
    await session.refresh(build)
    await enqueue_job(
        session,
        "build.deployment",
        {"build_id": str(build.id)},
        project_id=deployment.project_id,
        created_by=actor_id,
    )


async def rollback(
    session: AsyncSession, deployment: Deployment, actor_id: uuid.UUID
) -> Deployment:
    """Instant rollback: swap active/previous build ids (FR-13.5). A stopped
    endpoint changes version and stays stopped. A build still in flight is
    superseded, so it can't undo the rollback when it finishes."""
    # Locked against a cutover: swap what is there now, not what was read.
    await session.refresh(deployment, with_for_update=True)
    if deployment.previous_build_id is None:
        raise ApiError("resource.conflict", "No previous build to roll back to.", 409)
    current = deployment.active_build_id
    deployment.active_build_id = deployment.previous_build_id
    deployment.previous_build_id = current
    # "building" with a build to roll back to is a stopped endpoint's redeploy.
    stays_off = deployment.status in (DeployStatus.stopped, DeployStatus.building)
    deployment.status = DeployStatus.stopped if stays_off else DeployStatus.healthy
    await session.execute(
        update(DeploymentBuild)
        .where(
            DeploymentBuild.deployment_id == deployment.id,
            DeploymentBuild.status.in_(
                (BuildStatus.queued, BuildStatus.building, BuildStatus.testing)
            ),
        )
        .values(
            status=BuildStatus.failed,
            error="Superseded: the deployment was rolled back while this build ran.",
        )
    )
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
    await audit(
        session,
        "deployment.rolled_back",
        actor_id=actor_id,
        target=f"deployment:{deployment.id}",
        payload={"registry_version_id": str(deployment.registry_version_id)},
    )
    return deployment


async def stop(session: AsyncSession, deployment: Deployment, actor_id: uuid.UUID) -> Deployment:
    deployment.status = DeployStatus.stopped
    session.add(deployment)
    await session.commit()
    await session.refresh(deployment)
    await audit(
        session,
        "deployment.stopped",
        actor_id=actor_id,
        target=f"deployment:{deployment.id}",
    )
    return deployment


async def set_rate_limit(
    session: AsyncSession, deployment: Deployment, limit: int | None, actor_id: uuid.UUID
) -> Deployment:
    """R3.5: a cap on this endpoint's own serving traffic, checked in
    endpoint_predict against the "endpoint" ratelimit scope keyed by
    deployment id — independent of the platform-wide limiter, which
    buckets by caller identity rather than by deployment."""
    deployment.rate_limit_per_minute = limit
    session.add(deployment)
    await session.commit()
    await session.refresh(deployment)
    await audit(
        session,
        "deployment.rate_limit_changed",
        actor_id=actor_id,
        target=f"deployment:{deployment.id}",
        payload={"rate_limit_per_minute": limit},
    )
    return deployment


async def set_sampling_rate(
    session: AsyncSession, deployment: Deployment, rate: float, actor_id: uuid.UUID
) -> Deployment:
    """R6.4: trades monitoring precision for storage/query cost on a noisy
    endpoint — checked in monitor.service.log_prediction, which always
    logs an error regardless, so this never hides a real problem, only
    thins out routine successful traffic."""
    deployment.config = {**(deployment.config or {}), "sampling_rate": rate}
    session.add(deployment)
    await session.commit()
    await session.refresh(deployment)
    await audit(
        session,
        "deployment.sampling_rate_changed",
        actor_id=actor_id,
        target=f"deployment:{deployment.id}",
        payload={"sampling_rate": rate},
    )
    return deployment


async def create_endpoint_key(
    session: AsyncSession, deployment: Deployment, name: str, actor_id: uuid.UUID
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
    # Never the plaintext/hash in the audit payload — only that a key was minted.
    await audit(
        session,
        "deployment.key_created",
        actor_id=actor_id,
        target=f"deployment:{deployment.id}",
        payload={"key_id": str(key.id), "name": key.name},
    )
    return key, plain


async def list_endpoint_keys(
    session: AsyncSession, deployment_id: uuid.UUID
) -> list[EndpointKey]:
    """R3.5: never the hash or plaintext — just what's needed to recognize
    and manage a key (name, when it was minted, whether it's revoked)."""
    rows = await session.scalars(
        select(EndpointKey)
        .where(EndpointKey.deployment_id == deployment_id)
        .order_by(EndpointKey.created_at.desc())
    )
    return list(rows.all())


async def revoke_endpoint_key(
    session: AsyncSession, deployment: Deployment, key_id: uuid.UUID, actor_id: uuid.UUID
) -> EndpointKey:
    """R3.5: the data model (revoked_at, already checked by
    authenticate_endpoint) has supported this since the key was first
    minted — only the endpoint to actually set it was missing."""
    key = await session.get(EndpointKey, key_id)
    if key is None or key.deployment_id != deployment.id:
        raise ApiError("resource.not_found", "Endpoint key not found.", 404)
    if key.revoked_at is not None:
        raise ApiError("resource.conflict", "Key already revoked.", 409)
    key.revoked_at = _now()
    session.add(key)
    await session.commit()
    await session.refresh(key)
    await audit(
        session,
        "deployment.key_revoked",
        actor_id=actor_id,
        target=f"deployment:{deployment.id}",
        payload={"key_id": str(key.id), "name": key.name},
    )
    return key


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
