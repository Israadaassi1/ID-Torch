"""Deployment endpoints (FR-13). Two groups:
/projects/... and /deployments/...  — control plane (JWT + RBAC)
/endpoints/{slug}/...               — serving plane (endpoint-key auth)
"""

import math
import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, status
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.auth.deps import CurrentUser
from studio_api.db import get_session
from studio_api.deploy import inference
from studio_api.deploy import service as deploy_service
from studio_api.deploy.openapi_doc import build_endpoint_openapi
from studio_api.errors import ApiError
from studio_api.models import (
    BuildStatus,
    Deployment,
    DeploymentBuild,
    DeployStatus,
    ProjectMember,
    RegistryModel,
    RegistryVersion,
    Role,
)
from studio_api.models.project import ROLE_ORDER
from studio_api.projects.deps import ProjectCtx, require_project_role
from studio_api.storage import service as storage

router = APIRouter(tags=["deployments"])
serving = APIRouter(tags=["serving"])

Session = Annotated[AsyncSession, Depends(get_session)]
ProjectViewer = Annotated[ProjectCtx, Depends(require_project_role(Role.viewer))]
ProjectEditor = Annotated[ProjectCtx, Depends(require_project_role(Role.editor))]


class CreateDeploymentRequest(BaseModel):
    registry_version_id: uuid.UUID
    name: str = Field(min_length=1, max_length=80)


class RedeployRequest(BaseModel):
    registry_version_id: uuid.UUID


class SetRateLimitRequest(BaseModel):
    # None clears the deployment-specific cap (platform defaults still apply).
    rate_limit_per_minute: int | None = Field(default=None, ge=1, le=100_000)


class SetSamplingRateRequest(BaseModel):
    sampling_rate: float = Field(default=1.0, ge=0.0, le=1.0)


class DeploymentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    project_id: uuid.UUID
    registry_version_id: uuid.UUID
    slug: str
    status: DeployStatus
    active_build_id: uuid.UUID | None
    previous_build_id: uuid.UUID | None
    rate_limit_per_minute: int | None
    sampling_rate: float
    created_at: datetime


class CreateKeyRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)


class KeyResponse(BaseModel):
    id: uuid.UUID
    name: str
    key: str  # returned once at creation


class EndpointKeyResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    revoked_at: datetime | None
    created_at: datetime


class PredictRequest(BaseModel):
    # The third form is deeper nesting, as an image is; inference.py checks it.
    inputs: list[list[float]] | list[float] | list[list[list[Any]]]


class BuildResponse(BaseModel):
    id: uuid.UUID
    registry_version_id: uuid.UUID
    status: BuildStatus
    error: str | None
    created_at: datetime
    # R3.3 export UI: the parity report (torchscript_parity_max_abs,
    # onnx_parity_max_abs, onnx_included, output_shape, ok) build.py already
    # computes and stores on every build — never exposed until now.
    smoke_report: dict[str, Any] | None
    has_torchscript: bool
    has_onnx: bool
    # R3.3: a TorchServe archive exists for this build.
    has_mar: bool = False

    @classmethod
    def from_build(cls, build: DeploymentBuild) -> "BuildResponse":
        return cls(
            id=build.id,
            registry_version_id=build.registry_version_id,
            status=build.status,
            error=build.error,
            created_at=build.created_at,
            smoke_report=build.smoke_report,
            has_torchscript=bool(build.torchscript_key),
            has_onnx=bool(build.onnx_key),
            has_mar=bool(build.mar_key),
        )


async def _resolve_deployment(
    session: AsyncSession, deployment_id: uuid.UUID, user_id: uuid.UUID, min_role: Role
) -> Deployment:
    deployment = await session.get(Deployment, deployment_id)
    if deployment is None:
        raise ApiError("resource.not_found", "Deployment not found.", 404)
    member = await session.get(ProjectMember, (deployment.project_id, user_id))
    if member is None:
        raise ApiError("resource.not_found", "Deployment not found.", 404)
    if ROLE_ORDER[Role(member.role)] < ROLE_ORDER[min_role]:
        raise ApiError(
            "rbac.forbidden", f"This action requires the '{min_role.value}' role or higher.", 403
        )
    return deployment


async def _registry_version_in_project(
    session: AsyncSession, version_id: uuid.UUID, project_id: uuid.UUID
) -> RegistryVersion:
    version = await session.get(RegistryVersion, version_id)
    if version is None:
        raise ApiError("resource.not_found", "Registry version not found.", 404)
    model = await session.get(RegistryModel, version.registry_model_id)
    if model is None or model.project_id != project_id:
        raise ApiError("resource.not_found", "Registry version not found.", 404)
    return version


@router.post("/projects/{project_id}/deployments", status_code=status.HTTP_201_CREATED)
async def create_deployment(
    body: CreateDeploymentRequest, ctx: ProjectEditor
) -> DeploymentResponse:
    version = await _registry_version_in_project(
        ctx.session, body.registry_version_id, ctx.project.id
    )
    deployment = await deploy_service.create_deployment(
        ctx.session, ctx.project.id, ctx.user_id, version, body.name
    )
    return DeploymentResponse.model_validate(deployment)


@router.get("/projects/{project_id}/deployments")
async def list_deployments(ctx: ProjectViewer) -> list[DeploymentResponse]:
    rows = await ctx.session.scalars(
        select(Deployment)
        .where(Deployment.project_id == ctx.project.id)
        .order_by(Deployment.created_at.desc())
    )
    return [DeploymentResponse.model_validate(d) for d in rows.all()]


@router.get("/deployments/{deployment_id}")
async def get_deployment(
    deployment_id: uuid.UUID, user: CurrentUser, session: Session
) -> DeploymentResponse:
    deployment = await _resolve_deployment(session, deployment_id, user.id, Role.viewer)
    return DeploymentResponse.model_validate(deployment)


@router.get("/deployments/{deployment_id}/builds")
async def list_builds(
    deployment_id: uuid.UUID, user: CurrentUser, session: Session
) -> list[BuildResponse]:
    """Surfaces build history including failures — a failed redeploy no
    longer disrupts serving (R3.2: the old build keeps serving), so this is
    the only place that failure becomes visible at all."""
    await _resolve_deployment(session, deployment_id, user.id, Role.viewer)
    rows = await session.scalars(
        select(DeploymentBuild)
        .where(DeploymentBuild.deployment_id == deployment_id)
        .order_by(DeploymentBuild.created_at.desc())
    )
    return [BuildResponse.from_build(b) for b in rows.all()]


@router.get("/deployments/{deployment_id}/bundle")
async def download_bundle(
    deployment_id: uuid.UUID, user: CurrentUser, session: Session
) -> RedirectResponse:
    """FR-13.6: a downloadable, self-contained alternative to the managed
    endpoint, built from the active build's own artifacts."""
    deployment = await _resolve_deployment(session, deployment_id, user.id, Role.viewer)
    if deployment.active_build_id is None:
        raise ApiError("resource.conflict", "This deployment has no build yet.", 409)
    build = await session.get(DeploymentBuild, deployment.active_build_id)
    if build is None or not build.bundle_key:
        raise ApiError("resource.not_found", "This build has no self-host bundle.", 404)
    url = storage.presign_get(
        "bundles", build.bundle_key, download_name=f"{deployment.slug}-self-host.zip"
    )
    return RedirectResponse(url, status_code=307)


async def _resolve_build_artifact(
    session: AsyncSession,
    deployment_id: uuid.UUID,
    build_id: uuid.UUID,
    user_id: uuid.UUID,
    key_attr: str,
    kind: str,
) -> str:
    """Shared lookup for the per-build export downloads below — any build
    belonging to this deployment, not just the currently active one, so a
    user can still get yesterday's TorchScript file after a redeploy."""
    deployment = await _resolve_deployment(session, deployment_id, user_id, Role.viewer)
    build = await session.get(DeploymentBuild, build_id)
    if build is None or build.deployment_id != deployment.id:
        raise ApiError("resource.not_found", "Build not found.", 404)
    key = getattr(build, key_attr)
    if not key:
        raise ApiError("resource.not_found", f"This build has no {kind} artifact.", 404)
    return str(key)


@router.get("/deployments/{deployment_id}/builds/{build_id}/torchscript")
async def download_torchscript(
    deployment_id: uuid.UUID, build_id: uuid.UUID, user: CurrentUser, session: Session
) -> RedirectResponse:
    """R3.3 export UI: direct access to one build's exported artifact,
    independent of the self-host bundle (FR-13.6) — someone who just wants
    the raw TorchScript file shouldn't have to unzip a bundle for it."""
    key = await _resolve_build_artifact(
        session, deployment_id, build_id, user.id, "torchscript_key", "TorchScript"
    )
    url = storage.presign_get("exports", key, download_name="model.ts")
    return RedirectResponse(url, status_code=307)


@router.get("/deployments/{deployment_id}/builds/{build_id}/mar")
async def download_mar(
    deployment_id: uuid.UUID, build_id: uuid.UUID, user: CurrentUser, session: Session
) -> RedirectResponse:
    """R3.3, FR-13.2: the TorchServe model archive for one build.

    Per-build rather than active-build-only, like the TorchScript and ONNX
    routes above and unlike the self-host bundle: an operator registering a
    model with TorchServe may well want the archive for the build they
    already validated, not whichever one happens to be serving now."""
    key = await _resolve_build_artifact(
        session, deployment_id, build_id, user.id, "mar_key", "TorchServe archive"
    )
    url = storage.presign_get("bundles", key, download_name="model.mar")
    return RedirectResponse(url, status_code=307)


@router.get("/deployments/{deployment_id}/builds/{build_id}/onnx")
async def download_onnx(
    deployment_id: uuid.UUID, build_id: uuid.UUID, user: CurrentUser, session: Session
) -> RedirectResponse:
    key = await _resolve_build_artifact(
        session, deployment_id, build_id, user.id, "onnx_key", "ONNX"
    )
    url = storage.presign_get("exports", key, download_name="model.onnx")
    return RedirectResponse(url, status_code=307)


@router.post("/deployments/{deployment_id}/redeploy")
async def redeploy(
    deployment_id: uuid.UUID, body: RedeployRequest, user: CurrentUser, session: Session
) -> DeploymentResponse:
    deployment = await _resolve_deployment(session, deployment_id, user.id, Role.editor)
    version = await _registry_version_in_project(
        session, body.registry_version_id, deployment.project_id
    )
    await deploy_service.redeploy(session, deployment, version, user.id)
    await session.refresh(deployment)  # pick up eager-build cutover
    return DeploymentResponse.model_validate(deployment)


@router.post("/deployments/{deployment_id}/rollback")
async def rollback(
    deployment_id: uuid.UUID, user: CurrentUser, session: Session
) -> DeploymentResponse:
    deployment = await _resolve_deployment(session, deployment_id, user.id, Role.editor)
    updated = await deploy_service.rollback(session, deployment, user.id)
    return DeploymentResponse.model_validate(updated)


@router.post("/deployments/{deployment_id}/stop")
async def stop_deployment(
    deployment_id: uuid.UUID, user: CurrentUser, session: Session
) -> DeploymentResponse:
    deployment = await _resolve_deployment(session, deployment_id, user.id, Role.editor)
    updated = await deploy_service.stop(session, deployment, user.id)
    return DeploymentResponse.model_validate(updated)


@router.patch("/deployments/{deployment_id}/rate-limit")
async def set_rate_limit(
    deployment_id: uuid.UUID, body: SetRateLimitRequest, user: CurrentUser, session: Session
) -> DeploymentResponse:
    deployment = await _resolve_deployment(session, deployment_id, user.id, Role.editor)
    updated = await deploy_service.set_rate_limit(
        session, deployment, body.rate_limit_per_minute, user.id
    )
    return DeploymentResponse.model_validate(updated)


@router.patch("/deployments/{deployment_id}/sampling-rate")
async def set_sampling_rate(
    deployment_id: uuid.UUID, body: SetSamplingRateRequest, user: CurrentUser, session: Session
) -> DeploymentResponse:
    deployment = await _resolve_deployment(session, deployment_id, user.id, Role.editor)
    updated = await deploy_service.set_sampling_rate(
        session, deployment, body.sampling_rate, user.id
    )
    return DeploymentResponse.model_validate(updated)


@router.post("/deployments/{deployment_id}/keys", status_code=status.HTTP_201_CREATED)
async def create_key(
    deployment_id: uuid.UUID, body: CreateKeyRequest, user: CurrentUser, session: Session
) -> KeyResponse:
    deployment = await _resolve_deployment(session, deployment_id, user.id, Role.editor)
    key, plain = await deploy_service.create_endpoint_key(session, deployment, body.name, user.id)
    return KeyResponse(id=key.id, name=key.name, key=plain)


@router.get("/deployments/{deployment_id}/keys")
async def list_keys(
    deployment_id: uuid.UUID, user: CurrentUser, session: Session
) -> list[EndpointKeyResponse]:
    await _resolve_deployment(session, deployment_id, user.id, Role.viewer)
    keys = await deploy_service.list_endpoint_keys(session, deployment_id)
    return [EndpointKeyResponse.model_validate(k) for k in keys]


@router.post("/deployments/{deployment_id}/keys/{key_id}/revoke")
async def revoke_key(
    deployment_id: uuid.UUID, key_id: uuid.UUID, user: CurrentUser, session: Session
) -> EndpointKeyResponse:
    deployment = await _resolve_deployment(session, deployment_id, user.id, Role.editor)
    key = await deploy_service.revoke_endpoint_key(session, deployment, key_id, user.id)
    return EndpointKeyResponse.model_validate(key)


# --- Serving plane (endpoint-key auth, not JWT) ------------------------------


async def _load_active(session: AsyncSession, slug: str) -> tuple[Deployment, DeploymentBuild]:
    deployment = await session.scalar(select(Deployment).where(Deployment.slug == slug))
    if deployment is None:
        raise ApiError("resource.not_found", "Endpoint not found.", 404)
    serving = deploy_service.SERVING_STATUSES
    if deployment.status not in serving or deployment.active_build_id is None:
        raise ApiError("resource.conflict", f"Endpoint is {deployment.status.value}.", 503)
    build = await session.get(DeploymentBuild, deployment.active_build_id)
    if build is None or not build.torchscript_key:
        raise ApiError("resource.conflict", "Endpoint has no serving artifact.", 503)
    return deployment, build


@serving.get("/endpoints/{slug}/health")
async def endpoint_health(slug: str, session: Session) -> dict[str, str]:
    deployment = await session.scalar(select(Deployment).where(Deployment.slug == slug))
    if deployment is None:
        raise ApiError("resource.not_found", "Endpoint not found.", 404)
    return {"status": deployment.status.value}


@serving.get("/endpoints/{slug}/metadata")
async def endpoint_metadata(slug: str, session: Session) -> dict[str, Any]:
    _deployment, build = await _load_active(session, slug)
    return {"slug": slug, "signature": build.signature, "runtime": "torchscript"}


@serving.get("/endpoints/{slug}/openapi.json")
async def endpoint_openapi(slug: str, session: Session) -> dict[str, Any]:
    """R3.5: a minimal OpenAPI doc scoped to this one endpoint's `/predict`
    shape, built from its build signature — for Swagger UI or client
    codegen, as distinct from the whole app's own `/api/v1/openapi.json`."""
    from studio_api.settings import get_settings

    _deployment, build = await _load_active(session, slug)
    return build_endpoint_openapi(slug, build.signature, get_settings().api_base_url)


def _storable(value: Any) -> Any:
    """The request as the prediction log can keep it: JSONB has no NaN or
    Infinity, and a rejected request must still be logged."""
    if isinstance(value, list):
        return [_storable(item) for item in value]
    if isinstance(value, int) and abs(value) < 2**63:
        return value
    return value if isinstance(value, float) and math.isfinite(value) else None


@serving.post("/endpoints/{slug}/predict")
async def endpoint_predict(
    slug: str,
    body: PredictRequest,
    session: Session,
    x_endpoint_key: Annotated[str | None, Header()] = None,
) -> dict[str, Any]:
    import time

    from studio_api.monitor.service import log_prediction

    deployment, build = await _load_active(session, slug)
    if x_endpoint_key is None or not await deploy_service.authenticate_endpoint(
        session, deployment.id, x_endpoint_key
    ):
        raise ApiError("auth.invalid_credentials", "A valid X-Endpoint-Key is required.", 401)
    assert build.torchscript_key is not None

    # R3.5: a cap on this endpoint's own traffic, independent of (and in
    # addition to) the platform-wide limiter — bucketed by deployment, not
    # by caller, so it bounds total load regardless of how many distinct
    # keys or IPs are calling it.
    if deployment.rate_limit_per_minute is not None:
        from studio_api.ratelimit.service import check_rate_limit

        decision = await check_rate_limit(
            "endpoint", str(deployment.id), deployment.rate_limit_per_minute
        )
        if not decision.allowed:
            raise ApiError(
                "rate.limited",
                "This endpoint has exceeded its configured rate limit.",
                429,
                {"retry_after_seconds": decision.retry_after_seconds},
            )

    # Nothing to write yet: don't hold a database connection while the model runs.
    deployment_id, sampling_rate = deployment.id, deployment.sampling_rate
    build_id, torchscript_key = build.id, build.torchscript_key
    signature = build.signature or {}
    await session.commit()

    started = time.perf_counter()
    is_error = False
    result: dict[str, Any] = {}
    try:
        result = await inference.predict(
            build_id,
            torchscript_key,
            body.inputs,
            signature.get("dtype", "float32"),
            signature.get("input_shape"),
        )
    except Exception:  # noqa: BLE001 — record the error before surfacing
        is_error = True
        raise
    finally:
        waited = inference.start_wait_seconds.get()
        latency_ms = max(0.0, time.perf_counter() - started - waited) * 1000
        await log_prediction(
            session, deployment_id, _storable(body.inputs), result, latency_ms, is_error,
            sampling_rate,
        )
    return result
