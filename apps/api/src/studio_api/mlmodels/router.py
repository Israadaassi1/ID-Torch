import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.auth.deps import CurrentUser
from studio_api.db import get_session
from studio_api.errors import ApiError
from studio_api.mlmodels import service
from studio_api.mlmodels.templates import TEMPLATES
from studio_api.models import (
    MlModel,
    ModelTask,
    ModelVersion,
    Project,
    ProjectMember,
    Role,
    VersionAuthor,
)
from studio_api.models.project import ROLE_ORDER
from studio_api.projects.deps import ProjectCtx, require_project_role

router = APIRouter(tags=["models"])

Session = Annotated[AsyncSession, Depends(get_session)]
ProjectViewer = Annotated[ProjectCtx, Depends(require_project_role(Role.viewer))]
ProjectEditor = Annotated[ProjectCtx, Depends(require_project_role(Role.editor))]


# --- Schemas ----------------------------------------------------------------


class CreateModelRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    task: ModelTask = ModelTask.custom
    template: str | None = None
    template_params: dict[str, int | list[int]] | None = None


class ModelResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    task: ModelTask
    created_at: datetime


class VersionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    ml_model_id: uuid.UUID
    version: int
    ir: dict[str, Any] | None
    entrypoint: str
    shape_report: dict[str, Any] | None
    created_by: VersionAuthor
    created_at: datetime


class FileEntry(BaseModel):
    path: str = Field(min_length=1, max_length=200)
    content: str


class SaveCodeRequest(BaseModel):
    files: list[FileEntry] = Field(min_length=1)


class SaveIrRequest(BaseModel):
    ir: dict[str, Any]


class FilesResponse(BaseModel):
    files: dict[str, str]


class TemplatesResponse(BaseModel):
    templates: list[str]


# --- Access resolution --------------------------------------------------------


async def resolve_model(
    session: AsyncSession, model_id: uuid.UUID, user_id: uuid.UUID, min_role: Role
) -> MlModel:
    row = (
        await session.execute(
            select(MlModel, ProjectMember.role)
            .join(Project, Project.id == MlModel.project_id)
            .join(
                ProjectMember,
                (ProjectMember.project_id == Project.id) & (ProjectMember.user_id == user_id),
                isouter=True,
            )
            .where(
                MlModel.id == model_id,
                MlModel.deleted_at.is_(None),
                Project.deleted_at.is_(None),
            )
        )
    ).first()
    if row is None or row[1] is None:
        raise ApiError("resource.not_found", "Model not found.", 404)
    if ROLE_ORDER[Role(row[1])] < ROLE_ORDER[min_role]:
        raise ApiError(
            "rbac.forbidden", f"This action requires the '{min_role.value}' role or higher.", 403
        )
    model: MlModel = row[0]
    return model


# --- Routes -------------------------------------------------------------------


@router.get("/model-templates")
async def list_templates(user: CurrentUser) -> TemplatesResponse:
    return TemplatesResponse(templates=TEMPLATES)


@router.post("/projects/{project_id}/models", status_code=status.HTTP_201_CREATED)
async def create_model(body: CreateModelRequest, ctx: ProjectEditor) -> VersionResponse:
    _model, version = await service.create_model(
        ctx.session,
        ctx.project.id,
        ctx.user_id,
        body.name,
        body.task,
        body.template,
        body.template_params,
    )
    return VersionResponse.model_validate(version)


@router.get("/projects/{project_id}/models")
async def list_models(ctx: ProjectViewer) -> list[ModelResponse]:
    rows = await ctx.session.scalars(
        select(MlModel)
        .where(MlModel.project_id == ctx.project.id, MlModel.deleted_at.is_(None))
        .order_by(MlModel.created_at.desc())
    )
    return [ModelResponse.model_validate(m) for m in rows.all()]


@router.get("/models/{model_id}")
async def get_model(model_id: uuid.UUID, user: CurrentUser, session: Session) -> ModelResponse:
    model = await resolve_model(session, model_id, user.id, Role.viewer)
    return ModelResponse.model_validate(model)


@router.get("/models/{model_id}/versions")
async def list_versions(
    model_id: uuid.UUID, user: CurrentUser, session: Session
) -> list[VersionResponse]:
    await resolve_model(session, model_id, user.id, Role.viewer)
    rows = await session.scalars(
        select(ModelVersion)
        .where(ModelVersion.ml_model_id == model_id)
        .order_by(ModelVersion.version.desc())
    )
    return [VersionResponse.model_validate(v) for v in rows.all()]


@router.put("/models/{model_id}/code")
async def save_code(
    model_id: uuid.UUID, body: SaveCodeRequest, user: CurrentUser, session: Session
) -> VersionResponse:
    model = await resolve_model(session, model_id, user.id, Role.editor)
    version = await service.save_code(
        session,
        model,
        model.project_id,
        user.id,
        {f.path: f.content for f in body.files},
    )
    return VersionResponse.model_validate(version)


@router.put("/models/{model_id}/ir")
async def save_ir(
    model_id: uuid.UUID, body: SaveIrRequest, user: CurrentUser, session: Session
) -> VersionResponse:
    model = await resolve_model(session, model_id, user.id, Role.editor)
    version = await service.save_ir(session, model, model.project_id, user.id, body.ir)
    return VersionResponse.model_validate(version)


@router.get("/model-versions/{version_id}")
async def get_version(
    version_id: uuid.UUID, user: CurrentUser, session: Session
) -> VersionResponse:
    version = await session.get(ModelVersion, version_id)
    if version is None:
        raise ApiError("resource.not_found", "Model version not found.", 404)
    await resolve_model(session, version.ml_model_id, user.id, Role.viewer)
    return VersionResponse.model_validate(version)


@router.get("/model-versions/{version_id}/files")
async def get_files(
    version_id: uuid.UUID, user: CurrentUser, session: Session
) -> FilesResponse:
    version = await session.get(ModelVersion, version_id)
    if version is None:
        raise ApiError("resource.not_found", "Model version not found.", 404)
    await resolve_model(session, version.ml_model_id, user.id, Role.viewer)
    return FilesResponse(files=await service.load_snapshot(version.code_snapshot_key))
