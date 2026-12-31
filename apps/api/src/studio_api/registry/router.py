"""Registry endpoints (FR-12, FR-16.4 approval gate)."""

import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, status
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.auth.deps import CurrentUser
from studio_api.db import get_session
from studio_api.errors import ApiError
from studio_api.models import (
    ProjectMember,
    RegistryModel,
    RegistryVersion,
    Role,
    Run,
    Stage,
)
from studio_api.models.project import ROLE_ORDER
from studio_api.projects.deps import ProjectCtx, require_project_role
from studio_api.projects.scope import key_project
from studio_api.registry import service
from studio_api.storage import service as storage

router = APIRouter(tags=["registry"])

Session = Annotated[AsyncSession, Depends(get_session)]
ProjectViewer = Annotated[ProjectCtx, Depends(require_project_role(Role.viewer))]
ProjectEditor = Annotated[ProjectCtx, Depends(require_project_role(Role.editor))]


class CreateRegistryModelRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=2000)


class RegistryModelResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    description: str | None
    created_at: datetime


class RegisterVersionRequest(BaseModel):
    run_id: uuid.UUID


class SetStageRequest(BaseModel):
    stage: Stage


class RegistryVersionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    registry_model_id: uuid.UUID
    version: int
    run_id: uuid.UUID | None
    stage: Stage
    signature: dict[str, Any] | None
    metrics: dict[str, Any] | None
    size_bytes: int | None
    created_at: datetime
    promotion_requested_by: uuid.UUID | None
    promotion_requested_at: datetime | None


async def _resolve_model(
    session: AsyncSession,
    model_id: uuid.UUID,
    user_id: uuid.UUID,
    min_role: Role,
    not_found: str = "Registry model not found.",
) -> tuple[RegistryModel, Role]:
    model = await session.get(RegistryModel, model_id)
    if model is None or model.deleted_at is not None:
        raise ApiError("resource.not_found", not_found, 404)
    member = await session.get(ProjectMember, (model.project_id, user_id))
    if member is None:
        raise ApiError("resource.not_found", not_found, 404)
    role = Role(member.role)
    if ROLE_ORDER[role] < ROLE_ORDER[min_role]:
        raise ApiError(
            "rbac.forbidden", f"This action requires the '{min_role.value}' role or higher.", 403
        )
    return model, role


async def _resolve_version(
    session: AsyncSession, version_id: uuid.UUID, user_id: uuid.UUID, min_role: Role
) -> tuple[RegistryVersion, RegistryModel, Role]:
    version = await session.get(RegistryVersion, version_id)
    if version is None:
        raise ApiError("resource.not_found", "Registry version not found.", 404)
    model, role = await _resolve_model(
        session, version.registry_model_id, user_id, min_role, "Registry version not found."
    )
    return version, model, role


@router.post("/projects/{project_id}/registry", status_code=status.HTTP_201_CREATED)
async def create_registry_model(
    body: CreateRegistryModelRequest, ctx: ProjectEditor
) -> RegistryModelResponse:
    model = await service.create_registry_model(
        ctx.session, ctx.project.id, body.name, body.description
    )
    return RegistryModelResponse.model_validate(model)


@router.get("/projects/{project_id}/registry")
async def list_registry_models(ctx: ProjectViewer) -> list[RegistryModelResponse]:
    rows = await ctx.session.scalars(
        select(RegistryModel)
        .where(
            RegistryModel.project_id == ctx.project.id,
            RegistryModel.deleted_at.is_(None),
        )
        .order_by(RegistryModel.created_at.desc())
    )
    return [RegistryModelResponse.model_validate(m) for m in rows.all()]


@router.post("/registry/{model_id}/versions", status_code=status.HTTP_201_CREATED)
async def register_version(
    model_id: uuid.UUID, body: RegisterVersionRequest, user: CurrentUser, session: Session
) -> RegistryVersionResponse:
    model, _role = await _resolve_model(session, model_id, user.id, Role.editor)
    run = await session.get(Run, body.run_id)
    if run is None or run.project_id != model.project_id:
        raise ApiError("resource.not_found", "Run not found in this project.", 404)
    version = await service.register_version(session, model, run, user.id)
    return RegistryVersionResponse.model_validate(version)


@router.get("/registry/{model_id}/versions")
async def list_versions(
    model_id: uuid.UUID, user: CurrentUser, session: Session
) -> list[RegistryVersionResponse]:
    await _resolve_model(session, model_id, user.id, Role.viewer)
    versions = await service.list_versions(session, model_id)
    return [RegistryVersionResponse.model_validate(v) for v in versions]


@router.get("/registry-versions/{version_id}")
async def get_version(
    version_id: uuid.UUID, user: CurrentUser, session: Session
) -> RegistryVersionResponse:
    version, _model, _role = await _resolve_version(session, version_id, user.id, Role.viewer)
    return RegistryVersionResponse.model_validate(version)


@router.post("/registry-versions/{version_id}/stage")
async def set_stage(
    version_id: uuid.UUID, body: SetStageRequest, user: CurrentUser, session: Session
) -> RegistryVersionResponse:
    version, model, role = await _resolve_version(session, version_id, user.id, Role.editor)
    # Production promotion may require admin approval (FR-16.4, per-project).
    project = await _project(session, model.project_id)
    require_admin = bool(project.settings.get("require_prod_approval"))
    if (
        body.stage == Stage.production
        and require_admin
        and ROLE_ORDER[role] < ROLE_ORDER[Role.admin]
    ):
        raise ApiError(
            "rbac.forbidden",
            "Promoting to production requires an admin in this project.",
            403,
        )
    # An admin's key holds the admin's role, but the approval is a person's to give.
    if body.stage == Stage.production and require_admin and key_project(session) is not None:
        raise ApiError(
            "rbac.forbidden",
            "Promoting to production requires signing in, not an API key.",
            403,
        )
    updated = await service.set_stage(session, version, model, body.stage, user.id)
    return RegistryVersionResponse.model_validate(updated)


@router.post("/registry-versions/{version_id}/request-promotion")
async def request_promotion(
    version_id: uuid.UUID, user: CurrentUser, session: Session
) -> RegistryVersionResponse:
    """R7.5: the editor-facing half of the approval gate `set_stage` already
    enforces — asks an admin to do what this actor isn't allowed to."""
    version, model, _role = await _resolve_version(session, version_id, user.id, Role.editor)
    updated = await service.request_promotion(session, version, model, user.id)
    return RegistryVersionResponse.model_validate(updated)


@router.post("/registry-versions/{version_id}/reject-promotion")
async def reject_promotion(
    version_id: uuid.UUID, user: CurrentUser, session: Session
) -> RegistryVersionResponse:
    version, model, _role = await _resolve_version(session, version_id, user.id, Role.admin)
    updated = await service.reject_promotion(session, version, model, user.id)
    return RegistryVersionResponse.model_validate(updated)


@router.get("/registry-versions/{version_id}/download")
async def download_checkpoint(
    version_id: uuid.UUID, user: CurrentUser, session: Session
) -> RedirectResponse:
    version, _model, _role = await _resolve_version(session, version_id, user.id, Role.viewer)
    if not version.checkpoint_key:
        raise ApiError("resource.not_found", "This version has no checkpoint.", 404)
    url = storage.presign_get(
        "runs", version.checkpoint_key, download_name=f"model_v{version.version}.pt"
    )
    return RedirectResponse(url, status_code=307)


async def _project(session: AsyncSession, project_id: uuid.UUID) -> Any:
    from studio_api.models import Project

    project = await session.get(Project, project_id)
    assert project is not None
    return project
