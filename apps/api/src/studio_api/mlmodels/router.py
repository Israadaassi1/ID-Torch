import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from studio_ir import CostReport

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


class GenerateProjectRequest(BaseModel):
    dataset_version_id: uuid.UUID
    instruction: str = Field(min_length=1, max_length=2000)


class GenerateProjectResponse(BaseModel):
    version: VersionResponse
    summary: str
    files: list[str]


class CodeEditRequest(BaseModel):
    """An AI edit to one line range of a model file (R4.9, FR-5.3).

    Lines are 1-based and inclusive, matching the editor's own selection."""

    path: str = Field(default="model.py", min_length=1, max_length=255)
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    instruction: str = Field(min_length=1, max_length=2000)


class CodeEditResponse(BaseModel):
    """A proposal, not an applied change.

    `original` is the text the proposal replaces, returned so the client can
    render a diff and notice if the saved file moved on under its line
    numbers; applying it is a separate `PUT /models/{id}/code`."""

    original: str
    replacement: str
    explanation: str


class FilesResponse(BaseModel):
    files: dict[str, str]


class TemplatesResponse(BaseModel):
    templates: list[str]


# --- Access resolution --------------------------------------------------------


async def resolve_model(
    session: AsyncSession,
    model_id: uuid.UUID,
    user_id: uuid.UUID,
    min_role: Role,
    not_found: str = "Model not found.",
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
        raise ApiError("resource.not_found", not_found, 404)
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


@router.post("/models/{model_id}/code/edit")
async def propose_code_edit_route(
    model_id: uuid.UUID, body: CodeEditRequest, user: CurrentUser, session: Session
) -> CodeEditResponse:
    """Propose an AI edit to a selected range of a model file (FR-5.3).

    Nothing is written: the response is replacement text for the editor to
    show as a diff, which the user applies with `PUT /models/{id}/code` if
    they accept it. Editor role, because it spends the project's AI budget
    even though it changes no state."""
    model = await resolve_model(session, model_id, user.id, Role.editor)
    original, replacement, explanation = await service.propose_code_edit(
        session,
        model,
        model.project_id,
        body.path,
        body.start_line,
        body.end_line,
        body.instruction,
    )
    return CodeEditResponse(
        original=original, replacement=replacement, explanation=explanation
    )


@router.post("/models/{model_id}/generate-project")
async def generate_project_route(
    model_id: uuid.UUID, body: GenerateProjectRequest, user: CurrentUser, session: Session
) -> GenerateProjectResponse:
    """Full-project codegen (FR-6.1/6.2) as a direct action, independent of
    the agent chat: dataset.py/train.py/evaluate.py/config.yaml/
    requirements.txt/Dockerfile/README.md/tests, generated around the
    model's existing model.py and conditioned on a real dataset version and
    the detected hardware. Gated by a real lint+test sandbox run — on
    failure, nothing is saved and the gate's own output comes back in the
    error (ApiError.details)."""
    model = await resolve_model(session, model_id, user.id, Role.editor)
    new_version, summary, files = await service.generate_project_version(
        session, model, model.project_id, user.id, body.dataset_version_id, body.instruction
    )
    return GenerateProjectResponse(
        version=VersionResponse.model_validate(new_version), summary=summary, files=files
    )


@router.get("/model-versions/{version_id}")
async def get_version(
    version_id: uuid.UUID, user: CurrentUser, session: Session
) -> VersionResponse:
    version = await session.get(ModelVersion, version_id)
    if version is None:
        raise ApiError("resource.not_found", "Model version not found.", 404)
    await resolve_model(
        session, version.ml_model_id, user.id, Role.viewer, "Model version not found."
    )
    return VersionResponse.model_validate(version)


@router.get("/model-versions/{version_id}/files")
async def get_files(
    version_id: uuid.UUID, user: CurrentUser, session: Session
) -> FilesResponse:
    version = await session.get(ModelVersion, version_id)
    if version is None:
        raise ApiError("resource.not_found", "Model version not found.", 404)
    await resolve_model(
        session, version.ml_model_id, user.id, Role.viewer, "Model version not found."
    )
    return FilesResponse(files=await service.load_snapshot(version.code_snapshot_key))


@router.get("/model-versions/{version_id}/cost")
async def get_cost(
    version_id: uuid.UUID,
    user: CurrentUser,
    session: Session,
    batch: int = 32,
    optimizer: str = "adam",
) -> CostReport:
    """FLOP + memory estimate for a saved version (R4.6, FR-5.5) — the
    same analytic estimate the builder's footer shows, available without a
    round trip through the editor for programmatic consumers (the agent,
    docs generation)."""
    version = await session.get(ModelVersion, version_id)
    if version is None:
        raise ApiError("resource.not_found", "Model version not found.", 404)
    await resolve_model(
        session, version.ml_model_id, user.id, Role.viewer, "Model version not found."
    )
    return service.get_cost_estimate(version, batch, optimizer)
