"""HPO endpoints (FR-10.1/10.3/10.4)."""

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
from studio_api.hpo.runner import DEFAULT_SEARCH_SPACE
from studio_api.jobs import service as jobs_service
from studio_api.models import (
    DatasetVersion,
    HpoStudy,
    HpoTrial,
    ProjectMember,
    Role,
    StudyStatus,
    VersionStatus,
)
from studio_api.models.project import ROLE_ORDER
from studio_api.projects.deps import ProjectCtx, require_project_role

router = APIRouter(tags=["hpo"])

Session = Annotated[AsyncSession, Depends(get_session)]
ProjectViewer = Annotated[ProjectCtx, Depends(require_project_role(Role.viewer))]
ProjectEditor = Annotated[ProjectCtx, Depends(require_project_role(Role.editor))]


class CreateStudyRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    dataset_version_id: uuid.UUID
    direction: str = Field(default="maximize", pattern="^(maximize|minimize)$")
    algorithm: str = Field(default="tpe", pattern="^(tpe|random|grid)$")
    max_trials: int = Field(default=10, ge=1, le=100)
    label_column: str = Field(default="label", max_length=120)
    search_space: dict[str, Any] | None = None


class TrialResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    number: int
    params: dict[str, Any]
    value: float | None
    state: str


class StudyResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    objective: dict[str, Any]
    search_space: dict[str, Any]
    algorithm: str
    max_trials: int
    status: StudyStatus
    best_params: dict[str, Any] | None
    best_value: float | None
    summary_md: str | None
    created_at: datetime


async def _resolve_study(
    session: AsyncSession, study_id: uuid.UUID, user_id: uuid.UUID, min_role: Role
) -> HpoStudy:
    study = await session.get(HpoStudy, study_id)
    if study is None:
        raise ApiError("resource.not_found", "Study not found.", 404)
    member = await session.get(ProjectMember, (study.project_id, user_id))
    if member is None:
        raise ApiError("resource.not_found", "Study not found.", 404)
    if ROLE_ORDER[Role(member.role)] < ROLE_ORDER[min_role]:
        raise ApiError(
            "rbac.forbidden", f"This action requires the '{min_role.value}' role or higher.", 403
        )
    return study


@router.post("/projects/{project_id}/hpo-studies", status_code=status.HTTP_201_CREATED)
async def create_study(body: CreateStudyRequest, ctx: ProjectEditor) -> StudyResponse:
    dataset_version = await ctx.session.get(DatasetVersion, body.dataset_version_id)
    if dataset_version is None or dataset_version.status != VersionStatus.ready:
        raise ApiError("validation.failed", "Dataset version must exist and be ready.", 422)

    study = HpoStudy(
        project_id=ctx.project.id,
        dataset_version_id=body.dataset_version_id,
        name=body.name,
        objective={"metric": "val_accuracy", "direction": body.direction},
        search_space=body.search_space or DEFAULT_SEARCH_SPACE,
        algorithm=body.algorithm,
        max_trials=body.max_trials,
        label_column=body.label_column,
    )
    ctx.session.add(study)
    await ctx.session.commit()
    await ctx.session.refresh(study)

    job = await jobs_service.enqueue_job(
        ctx.session,
        "training.hpo_study",
        {"study_id": str(study.id)},
        project_id=ctx.project.id,
        created_by=ctx.user_id,
    )
    study.job_id = job.id
    ctx.session.add(study)
    await ctx.session.commit()
    await ctx.session.refresh(study)
    return StudyResponse.model_validate(study)


@router.get("/projects/{project_id}/hpo-studies")
async def list_studies(ctx: ProjectViewer) -> list[StudyResponse]:
    rows = await ctx.session.scalars(
        select(HpoStudy)
        .where(HpoStudy.project_id == ctx.project.id)
        .order_by(HpoStudy.created_at.desc())
    )
    return [StudyResponse.model_validate(s) for s in rows.all()]


@router.get("/hpo-studies/{study_id}")
async def get_study(study_id: uuid.UUID, user: CurrentUser, session: Session) -> StudyResponse:
    study = await _resolve_study(session, study_id, user.id, Role.viewer)
    return StudyResponse.model_validate(study)


@router.get("/hpo-studies/{study_id}/trials")
async def list_trials(
    study_id: uuid.UUID, user: CurrentUser, session: Session
) -> list[TrialResponse]:
    await _resolve_study(session, study_id, user.id, Role.viewer)
    rows = await session.scalars(
        select(HpoTrial).where(HpoTrial.study_id == study_id).order_by(HpoTrial.number)
    )
    return [TrialResponse.model_validate(t) for t in rows.all()]
