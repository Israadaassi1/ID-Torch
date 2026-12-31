"""HPO endpoints (FR-10.1/10.3/10.4)."""

import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api import quotas
from studio_api.auth.deps import CurrentUser
from studio_api.db import get_session
from studio_api.errors import ApiError
from studio_api.events.service import emit
from studio_api.hpo.model_trial import project_model_version, trainer_task
from studio_api.hpo.promote import picked_worst_trial, promotable_config
from studio_api.hpo.runner import (
    DEFAULT_MODEL_SEARCH_SPACE,
    DEFAULT_SEARCH_SPACE,
    check_study_model,
    launch_study,
    metric_for,
    trial_total,
    validate_search_space,
    visible_status,
)
from studio_api.jobs import service as jobs_service
from studio_api.models import (
    ActorType,
    HpoStudy,
    HpoTrial,
    Job,
    JobStatus,
    ProjectMember,
    Role,
    Run,
    StudyStatus,
    TrialState,
)
from studio_api.models.project import ROLE_ORDER
from studio_api.projects.deps import ProjectCtx, require_project_role

# Reused rather than re-implemented, so that sweeps and promoted runs can't
# drift from the regular create_run endpoint: its dataset check, and its
# response down to the code_hash lookup.
from studio_api.runs.router import (
    RunConfig,
    RunResponse,
    _project_dataset_version,
    _run_response,
)
from studio_api.training.trainers import check_fit

router = APIRouter(tags=["hpo"])

Session = Annotated[AsyncSession, Depends(get_session)]
ProjectViewer = Annotated[ProjectCtx, Depends(require_project_role(Role.viewer))]
ProjectEditor = Annotated[ProjectCtx, Depends(require_project_role(Role.editor))]


class CreateStudyRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    dataset_version_id: uuid.UUID
    direction: str = Field(default="maximize", pattern="^(maximize|minimize)$")
    algorithm: str = Field(default="tpe", pattern="^(tpe|random|grid)$")
    # R5.6: early-stops an unpromising trial using its per-epoch validation
    # metric instead of always running every trial to completion.
    pruner: str = Field(default="none", pattern="^(none|median|asha)$")
    max_trials: int = Field(default=10, ge=1, le=100)
    label_column: str = Field(default="label", max_length=120)
    search_space: dict[str, Any] | None = None
    # The model each trial trains. Omitted: a built-in stand-in network.
    model_version_id: uuid.UUID | None = None
    # Budgets for each trial: one that goes over is pruned, so it is never the
    # best. Memory is host RAM including Python and PyTorch (hpo/budget.py) and
    # needs a model version.
    max_trial_seconds: int | None = Field(default=None, ge=1, le=7 * 24 * 3600)
    max_trial_memory_mb: int | None = Field(default=None, ge=16, le=10_000_000)


class PromoteStudyRequest(BaseModel):
    # Needed only for a study without a model version of its own.
    model_version_id: uuid.UUID | None = None
    name: str | None = Field(default=None, max_length=120)


class TrialResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    number: int
    params: dict[str, Any]
    value: float | None
    state: str
    reason: str | None = None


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
    model_version_id: uuid.UUID | None = None
    # What POST /jobs/{job_id}/cancel takes.
    job_id: uuid.UUID | None = None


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


async def _study_response(session: AsyncSession, study: HpoStudy) -> StudyResponse:
    response = StudyResponse.model_validate(study)
    response.status, response.summary_md = await visible_status(session, study)
    return response


@router.post("/projects/{project_id}/hpo-studies", status_code=status.HTTP_201_CREATED)
async def create_study(body: CreateStudyRequest, ctx: ProjectEditor) -> StudyResponse:
    dataset_version = await _project_dataset_version(
        ctx.session, body.dataset_version_id, ctx.project.id
    )
    on_model = body.model_version_id is not None
    task = None
    if body.model_version_id is not None:
        task = await check_study_model(
            ctx.session, body.model_version_id, ctx.project.id, body.direction,
            dataset_version.schema_info, body.label_column,
        )
    search_space = body.search_space
    if search_space is None:
        search_space = DEFAULT_MODEL_SEARCH_SPACE if on_model else DEFAULT_SEARCH_SPACE
    validate_search_space(search_space, body.algorithm, on_model=on_model)
    if body.max_trial_memory_mb and not on_model:
        raise ApiError(
            "validation.failed",
            "The built-in network trains inside the worker, so its memory can't be "
            "measured. Choose a model version, or leave the memory budget out.",
            422,
        )
    budgets = body.model_dump(
        include={"max_trial_seconds", "max_trial_memory_mb"}, exclude_none=True
    )
    await quotas.check_training_quota(ctx.session, ctx.project.id)

    study = HpoStudy(
        project_id=ctx.project.id,
        dataset_version_id=body.dataset_version_id,
        name=body.name,
        objective={
            "metric": metric_for(body.direction, dataset_version.schema_info, task),
            "direction": body.direction,
            "pruner": body.pruner,
            **budgets,
        },
        search_space=search_space,
        algorithm=body.algorithm,
        max_trials=body.max_trials,
        label_column=body.label_column,
        model_version_id=body.model_version_id,
    )
    await launch_study(ctx.session, study, ctx.user_id)
    return StudyResponse.model_validate(study)


@router.get("/projects/{project_id}/hpo-studies")
async def list_studies(ctx: ProjectViewer) -> list[StudyResponse]:
    rows = await ctx.session.scalars(
        select(HpoStudy)
        .where(HpoStudy.project_id == ctx.project.id)
        .order_by(HpoStudy.created_at.desc())
    )
    return [await _study_response(ctx.session, s) for s in rows.all()]


@router.get("/hpo-studies/{study_id}")
async def get_study(study_id: uuid.UUID, user: CurrentUser, session: Session) -> StudyResponse:
    study = await _resolve_study(session, study_id, user.id, Role.viewer)
    return await _study_response(session, study)


@router.get("/hpo-studies/{study_id}/trials")
async def list_trials(
    study_id: uuid.UUID, user: CurrentUser, session: Session
) -> list[TrialResponse]:
    await _resolve_study(session, study_id, user.id, Role.viewer)
    rows = await session.scalars(
        select(HpoTrial).where(HpoTrial.study_id == study_id).order_by(HpoTrial.number)
    )
    return [TrialResponse.model_validate(t) for t in rows.all()]


@router.post("/hpo-studies/{study_id}/retry")
async def retry_study(study_id: uuid.UUID, user: CurrentUser, session: Session) -> StudyResponse:
    """Runs what a failed sweep is still missing. Completed and pruned trials
    are kept and count; failed ones stay as history and are made up."""
    study = await _resolve_study(session, study_id, user.id, Role.editor)
    visible, _ = await visible_status(session, study)
    if visible != StudyStatus.failed:
        raise ApiError("resource.conflict", "Only a failed sweep can be retried.", 409)
    if picked_worst_trial(study.objective):
        raise ApiError(
            "resource.conflict",
            "This older 'minimize' sweep minimized accuracy. Launch a new sweep instead.",
            409,
        )
    job = None if study.job_id is None else await session.get(Job, study.job_id)
    if job is not None and job.status in (JobStatus.queued, JobStatus.running):
        # Cancelled-before-start reads as failed; anything else is winding down.
        raise ApiError("resource.conflict", "This sweep's job is still finishing.", 409)
    done = await session.scalar(
        select(func.count())
        .select_from(HpoTrial)
        .where(HpoTrial.study_id == study.id, HpoTrial.state != TrialState.failed)
    )
    if (done or 0) >= trial_total(study.search_space, study.algorithm, study.max_trials):
        raise ApiError(
            "resource.conflict",
            "Every requested trial already ran. Launch a new sweep instead.",
            409,
        )
    await quotas.check_training_quota(session, study.project_id)
    # Conditional on what was just read: of two clicks, one queues a job.
    claimed = await session.execute(
        update(HpoStudy)
        .where(
            HpoStudy.id == study.id,
            HpoStudy.status == study.status,
            HpoStudy.job_id == study.job_id,
        )
        .values(status=StudyStatus.queued, summary_md=None, job_id=None)
        .execution_options(synchronize_session=False)
    )
    if not getattr(claimed, "rowcount", 0):
        raise ApiError("resource.conflict", "This sweep is already being retried.", 409)
    await session.refresh(study)
    # No commit of its own: the claim and the job are saved together, or the old
    # job, still winding down, sees a queued study nobody owns and fails it.
    await launch_study(session, study, user.id, resume=True)
    return await _study_response(session, study)


@router.post("/hpo-studies/{study_id}/promote", status_code=status.HTTP_201_CREATED)
async def promote_study(
    study_id: uuid.UUID, body: PromoteStudyRequest, user: CurrentUser, session: Session
) -> RunResponse:
    """Launches a real training run using the study's best trial — only the
    hyperparameters that actually transfer (see promotable_config's
    docstring on why hidden_dim and similar don't), on the study's own model
    version if it has one."""
    study = await _resolve_study(session, study_id, user.id, Role.editor)
    if study.status != StudyStatus.completed or not study.best_params:
        raise ApiError("resource.conflict", "Study has no best config to promote yet.", 409)
    if picked_worst_trial(study.objective):
        raise ApiError(
            "resource.conflict",
            "This older 'minimize' sweep minimized accuracy, so its best config is its "
            "worst. Run the sweep again before promoting.",
            409,
        )

    # A study that trained a model is promoted onto that model, whatever the
    # request names: its parameters were measured there.
    model_version_id = study.model_version_id or body.model_version_id
    if model_version_id is None:
        raise ApiError("validation.failed", "Choose a model version to train.", 422)
    version, model = await project_model_version(session, model_version_id, study.project_id)
    task = trainer_task(model)
    if study.model_version_id is None and task == "regression":
        # The built-in network treats the label as a class whatever it holds.
        raise ApiError(
            "validation.failed",
            "This sweep tuned a classifier, so its result does not apply to a regression "
            "model. Run a sweep with that model version instead.",
            422,
        )

    # Studies created before create_study checked ownership can point elsewhere.
    dataset_version = await _project_dataset_version(
        session, study.dataset_version_id, study.project_id
    )

    check_fit(model.task, version.shape_report, dataset_version.schema_info, study.label_column)
    overrides = promotable_config(study.best_params)
    overrides["task"] = task
    try:
        config = RunConfig(label_column=study.label_column, **overrides)
    except ValidationError as exc:
        # Studies created before the search space was validated.
        error = exc.errors()[0]
        raise ApiError(
            "validation.failed",
            f"This study's best {error['loc'][0]} can't be used for a run: {error['msg']}.",
            422,
        ) from exc

    await quotas.check_training_quota(session, study.project_id)
    run = Run(
        project_id=study.project_id,
        ml_model_id=model.id,
        model_version_id=version.id,
        dataset_version_id=dataset_version.id,
        name=body.name or f"{model.name} (from {study.name})"[:120],
        config=config.model_dump(),
        created_by=user.id,
    )
    session.add(run)
    await session.commit()
    await session.refresh(run)

    job = await jobs_service.enqueue_job(
        session,
        "training.run",
        {"run_id": str(run.id)},
        project_id=study.project_id,
        created_by=user.id,
    )
    run.job_id = job.id
    session.add(run)
    await session.commit()
    await session.refresh(run)

    await emit(
        session,
        event="run.created",
        project_id=study.project_id,
        payload={"run_id": str(run.id), "name": run.name},
        actor_type=ActorType.user,
        actor_id=user.id,
    )
    return await _run_response(session, run, version)
