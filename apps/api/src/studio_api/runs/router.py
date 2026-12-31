"""Run endpoints (FR-7.1–7.5, FR-8.1 partial)."""

import contextlib
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api import quotas
from studio_api.auth.deps import CurrentUser
from studio_api.db import get_session
from studio_api.errors import ApiError
from studio_api.events.service import emit, project_channel, publish
from studio_api.jobs import service as jobs_service
from studio_api.models import (
    ActorType,
    DatasetVersion,
    Diagnosis,
    Job,
    JobStatus,
    MetricSplit,
    MlModel,
    ModelVersion,
    ProjectMember,
    Role,
    Run,
    RunLog,
    RunMetric,
    RunStatus,
    VersionStatus,
)
from studio_api.models.project import ROLE_ORDER
from studio_api.projects.deps import ProjectCtx, require_project_role
from studio_api.training.trainers import check_fit

router = APIRouter(tags=["runs"])

Session = Annotated[AsyncSession, Depends(get_session)]
ProjectViewer = Annotated[ProjectCtx, Depends(require_project_role(Role.viewer))]
ProjectEditor = Annotated[ProjectCtx, Depends(require_project_role(Role.editor))]


class RunConfig(BaseModel):
    epochs: int = Field(default=5, ge=1, le=500)
    lr: float = Field(default=1e-3, gt=0)
    batch_size: int = Field(default=32, ge=1, le=4096)
    val_fraction: float = Field(default=0.2, gt=0, lt=0.9)
    label_column: str = Field(default="label", max_length=120)
    task: str = Field(default="classification", pattern="^(classification|regression)$")
    # R2.3: opt-in — None (the default) never stops early, preserving every
    # existing run's behavior. When set, training stops once the validation
    # score hasn't improved for this many consecutive epochs.
    early_stop_patience: int | None = Field(default=None, ge=1, le=100)


class CreateRunRequest(BaseModel):
    model_version_id: uuid.UUID
    dataset_version_id: uuid.UUID
    name: str | None = Field(default=None, max_length=120)
    seed: int = 42
    config: RunConfig = Field(default_factory=RunConfig)


class RunResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    project_id: uuid.UUID
    ml_model_id: uuid.UUID
    model_version_id: uuid.UUID
    dataset_version_id: uuid.UUID | None
    name: str
    seed: int
    status: RunStatus
    config: dict[str, Any]
    environment: dict[str, Any] | None  # R2.4: python/torch/device the run used
    code_hash: str | None = None  # R2.4: sha256 of the pinned model version's code snapshot
    best_metric: dict[str, Any] | None
    failure: dict[str, Any] | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class MetricSeries(BaseModel):
    split: MetricSplit
    name: str
    points: list[tuple[int, float]]


class LogsResponse(BaseModel):
    lines: list[dict[str, Any]]
    last_seq: int


class DiagnosisResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    run_id: uuid.UUID
    error_class: str
    root_cause: str
    explanation_md: str
    fixes: list[dict[str, Any]]
    code_refs: list[dict[str, Any]]


async def _resolve_run(
    session: AsyncSession, run_id: uuid.UUID, user_id: uuid.UUID, min_role: Role
) -> Run:
    run = await session.get(Run, run_id)
    if run is None:
        raise ApiError("resource.not_found", "Run not found.", 404)
    member = await session.get(ProjectMember, (run.project_id, user_id))
    if member is None:
        raise ApiError("resource.not_found", "Run not found.", 404)
    if ROLE_ORDER[Role(member.role)] < ROLE_ORDER[min_role]:
        raise ApiError(
            "rbac.forbidden", f"This action requires the '{min_role.value}' role or higher.", 403
        )
    return run


async def _project_dataset_version(
    session: AsyncSession, version_id: uuid.UUID | None, project_id: uuid.UUID
) -> DatasetVersion:
    """A run may only train on a ready dataset version of its own project.
    Ownership comes first: another project's id answers like a made-up one."""
    from studio_api.models import Dataset

    version = None if version_id is None else await session.get(DatasetVersion, version_id)
    dataset = None if version is None else await session.get(Dataset, version.dataset_id)
    if version is None or dataset is None or dataset.project_id != project_id:
        raise ApiError("resource.not_found", "Dataset version not found.", 404)
    if version.status != VersionStatus.ready:
        raise ApiError("validation.failed", "Dataset version must be ready.", 422)
    return version


async def _check_pair(
    session: AsyncSession,
    model_version_id: uuid.UUID,
    dataset_version: DatasetVersion,
    config: dict[str, Any],
) -> None:
    """A relaunch is checked like a new run: older runs never were."""
    label_column = str(config.get("label_column", "label"))
    version = await session.get(ModelVersion, model_version_id)
    model = None if version is None else await session.get(MlModel, version.ml_model_id)
    if version is not None and model is not None:
        check_fit(model.task, version.shape_report, dataset_version.schema_info, label_column)


def _code_hash(snapshot_key: str | None) -> str | None:
    """`ModelVersion.code_snapshot_key` is `{project_id}/{sha256_hex}.json`;
    surface just the hash, which is what identifies the code, not the path."""
    if not snapshot_key:
        return None
    name = snapshot_key.rsplit("/", 1)[-1]
    return name[: -len(".json")] if name.endswith(".json") else name


async def _run_response(
    session: AsyncSession, run: Run, version: ModelVersion | None = None
) -> RunResponse:
    if version is None:
        version = await session.get(ModelVersion, run.model_version_id)
    resp = RunResponse.model_validate(run)
    resp.code_hash = _code_hash(version.code_snapshot_key) if version else None
    return resp


@router.post("/projects/{project_id}/runs", status_code=status.HTTP_201_CREATED)
async def create_run(body: CreateRunRequest, ctx: ProjectEditor) -> RunResponse:
    version = await ctx.session.get(ModelVersion, body.model_version_id)
    if version is None:
        raise ApiError("resource.not_found", "Model version not found.", 404)
    model = await ctx.session.get(MlModel, version.ml_model_id)
    if model is None or model.project_id != ctx.project.id:
        raise ApiError("resource.not_found", "Model version not found.", 404)

    dataset_version = await _project_dataset_version(
        ctx.session, body.dataset_version_id, ctx.project.id
    )

    check_fit(
        model.task, version.shape_report, dataset_version.schema_info, body.config.label_column
    )
    await quotas.check_training_quota(ctx.session, ctx.project.id)
    run = Run(
        project_id=ctx.project.id,
        ml_model_id=model.id,
        model_version_id=version.id,
        dataset_version_id=dataset_version.id,
        name=body.name or f"{model.name} v{version.version}",
        seed=body.seed,
        config=body.config.model_dump(),
        created_by=ctx.user_id,
    )
    ctx.session.add(run)
    await ctx.session.commit()
    await ctx.session.refresh(run)

    job = await jobs_service.enqueue_job(
        ctx.session,
        "training.run",
        {"run_id": str(run.id)},
        project_id=ctx.project.id,
        created_by=ctx.user_id,
    )
    run.job_id = job.id
    ctx.session.add(run)
    await ctx.session.commit()
    await ctx.session.refresh(run)

    await emit(
        ctx.session,
        event="run.created",
        project_id=ctx.project.id,
        payload={"run_id": str(run.id), "name": run.name},
        actor_type=ActorType.user,
        actor_id=ctx.user_id,
    )
    return await _run_response(ctx.session, run, version)


@router.get("/projects/{project_id}/runs")
async def list_runs(ctx: ProjectViewer) -> list[RunResponse]:
    rows = (
        await ctx.session.scalars(
            select(Run).where(Run.project_id == ctx.project.id).order_by(Run.created_at.desc())
        )
    ).all()
    version_ids = {r.model_version_id for r in rows}
    versions = (
        await ctx.session.scalars(select(ModelVersion).where(ModelVersion.id.in_(version_ids)))
    ).all()
    hash_by_version = {v.id: _code_hash(v.code_snapshot_key) for v in versions}
    responses = [RunResponse.model_validate(r) for r in rows]
    for resp, r in zip(responses, rows, strict=True):
        resp.code_hash = hash_by_version.get(r.model_version_id)
    return responses


@router.get("/runs/{run_id}")
async def get_run(run_id: uuid.UUID, user: CurrentUser, session: Session) -> RunResponse:
    run = await _resolve_run(session, run_id, user.id, Role.viewer)
    return await _run_response(session, run)


@router.post("/runs/{run_id}/reproduce", status_code=status.HTTP_201_CREATED)
async def reproduce_run(run_id: uuid.UUID, user: CurrentUser, session: Session) -> RunResponse:
    """Re-launch with the identical model version, dataset version, config,
    and seed (FR-8.5). Model versions are immutable, so pinning the same
    version_id reproduces the exact code snapshot."""
    source = await _resolve_run(session, run_id, user.id, Role.editor)
    dataset_version = await _project_dataset_version(
        session, source.dataset_version_id, source.project_id
    )
    await _check_pair(session, source.model_version_id, dataset_version, source.config)
    await quotas.check_training_quota(session, source.project_id)
    run = Run(
        project_id=source.project_id,
        ml_model_id=source.ml_model_id,
        model_version_id=source.model_version_id,
        dataset_version_id=source.dataset_version_id,
        name=f"{source.name} (reproduce)",
        seed=source.seed,
        config=dict(source.config),
        created_by=user.id,
    )
    session.add(run)
    await session.commit()
    await session.refresh(run)
    job = await jobs_service.enqueue_job(
        session,
        "training.run",
        {"run_id": str(run.id)},
        project_id=source.project_id,
        created_by=user.id,
    )
    run.job_id = job.id
    session.add(run)
    await session.commit()
    await session.refresh(run)
    await emit(
        session,
        event="run.created",
        project_id=source.project_id,
        payload={"run_id": str(run.id), "name": run.name, "reproduced_from": str(run_id)},
        actor_type=ActorType.user,
        actor_id=user.id,
    )
    return await _run_response(session, run)


class ApplyFixRequest(BaseModel):
    fix_index: int = Field(default=0, ge=0)


@router.post("/runs/{run_id}/apply-fix", status_code=status.HTTP_201_CREATED)
async def apply_fix(
    run_id: uuid.UUID, body: ApplyFixRequest, user: CurrentUser, session: Session
) -> RunResponse:
    """FR-9.1 "applyable plan": re-launch a failed run with a diagnosed fix's
    config patch applied — "lower the learning rate" becomes an actual new
    run pinned to the concrete new value, not just advice to act on by hand.
    Only fixes the debugger could compute a patch for (build_fixes) carry
    one; most fixes (a code edit, an installed package) don't and stay
    suggestion-only, so this 422s for those rather than silently no-op'ing."""
    source = await _resolve_run(session, run_id, user.id, Role.editor)
    diagnosis = await session.scalar(select(Diagnosis).where(Diagnosis.run_id == run_id))
    if diagnosis is None:
        raise ApiError("resource.not_found", "No diagnosis for this run yet.", 404)
    if body.fix_index >= len(diagnosis.fixes):
        raise ApiError("validation.failed", "No fix at that index.", 422)
    fix = diagnosis.fixes[body.fix_index]
    patch = fix.get("config_patch")
    if not patch:
        raise ApiError(
            "validation.failed", "This fix has no applyable configuration change.", 422
        )

    dataset_version = await _project_dataset_version(
        session, source.dataset_version_id, source.project_id
    )
    await _check_pair(session, source.model_version_id, dataset_version, source.config)
    await quotas.check_training_quota(session, source.project_id)
    run = Run(
        project_id=source.project_id,
        ml_model_id=source.ml_model_id,
        model_version_id=source.model_version_id,
        dataset_version_id=source.dataset_version_id,
        name=f"{source.name} (fix: {fix['title']})"[:120],
        seed=source.seed,
        config={**source.config, **patch},
        created_by=user.id,
    )
    session.add(run)
    await session.commit()
    await session.refresh(run)
    job = await jobs_service.enqueue_job(
        session,
        "training.run",
        {"run_id": str(run.id)},
        project_id=source.project_id,
        created_by=user.id,
    )
    run.job_id = job.id
    session.add(run)
    await session.commit()
    await session.refresh(run)
    await emit(
        session,
        event="run.created",
        project_id=source.project_id,
        payload={"run_id": str(run.id), "name": run.name, "fix_applied_to": str(run_id)},
        actor_type=ActorType.user,
        actor_id=user.id,
    )
    return await _run_response(session, run)


@router.post("/runs/{run_id}/stop")
async def stop_run(run_id: uuid.UUID, user: CurrentUser, session: Session) -> RunResponse:
    run = await _resolve_run(session, run_id, user.id, Role.editor)
    # "stopped" is let through: the request that committed it may have died
    # before cancelling the job, and then only a repeat gets to do that.
    if run.status in (RunStatus.succeeded, RunStatus.failed):
        raise ApiError("run.not_pausable", f"Run already {run.status.value}.", 409)
    # Every unfinished state, so stop wins over a pause, resume or claim in
    # flight: they are conditional too, and the executor's own writes never
    # follow "stopped".
    stopped = await session.execute(
        update(Run)
        .where(
            Run.id == run.id,
            Run.status.in_(
                (RunStatus.queued, RunStatus.starting, RunStatus.running, RunStatus.paused)
            ),
        )
        .values(status=RunStatus.stopped, finished_at=func.now())
    )
    await session.commit()
    if getattr(stopped, "rowcount", 0):
        await _publish_status(run, RunStatus.stopped)
    # A trainer is stopped by cancelling its job: the executor sees that between
    # polls (FR-7.3 stop path).
    await _cancel_jobs(session, await _live_jobs(session, run.id))
    await session.refresh(run)
    return await _run_response(session, run)


def _back_to_paused(run_id: uuid.UUID, project_id: uuid.UUID) -> jobs_service.Settle:
    """A resume the broker would not take: the checkpoint is still there, so the
    run stays resumable. Only while still queued: a stop may have landed."""

    async def settle(session: AsyncSession) -> Callable[[AsyncSession], Awaitable[None]] | None:
        moved = await session.execute(
            update(Run)
            .where(Run.id == run_id, Run.status == RunStatus.queued)
            .values(status=RunStatus.paused)
        )
        if not getattr(moved, "rowcount", 0):
            return None

        async def announce(_session: AsyncSession) -> None:
            await publish(
                project_channel(project_id),
                "run.status",
                {"run_id": str(run_id), "status": RunStatus.paused.value},
            )

        return announce

    return settle


async def _publish_status(run: Run, status: RunStatus) -> None:
    await publish(
        project_channel(run.project_id),
        "run.status",
        {"run_id": str(run.id), "status": status.value},
    )


async def _live_jobs(session: AsyncSession, run_id: uuid.UUID) -> list[uuid.UUID]:
    """Every live job of the run, not only run.job_id: resume records that after
    the new job is already out."""
    jobs = await session.scalars(
        select(Job.id).where(
            Job.kind == "training.run",
            Job.args["run_id"].astext == str(run_id),
            Job.status.in_((JobStatus.queued, JobStatus.running)),
        )
    )
    return list(jobs.all())


async def _cancel_jobs(session: AsyncSession, job_ids: list[uuid.UUID]) -> None:
    for job_id in job_ids:
        job = await session.get(Job, job_id, populate_existing=True)
        if job is not None and job.status in (JobStatus.queued, JobStatus.running):
            with contextlib.suppress(ApiError):  # it finished in the meantime
                await jobs_service.cancel_job(session, job)


@router.post("/runs/{run_id}/pause")
async def pause_run(run_id: uuid.UUID, user: CurrentUser, session: Session) -> RunResponse:
    run = await _resolve_run(session, run_id, user.id, Role.editor)
    if run.status not in (RunStatus.starting, RunStatus.running):
        raise ApiError("run.not_pausable", f"Run is {run.status.value}, not running.", 409)
    # Set intent before cancelling: the executor's cancelled-path checks
    # this to tell a pause (checkpoint + suspend) apart from a stop.
    paused = await session.execute(
        update(Run)
        .where(Run.id == run.id, Run.status.in_((RunStatus.starting, RunStatus.running)))
        .values(status=RunStatus.paused)
    )
    # Which jobs, chosen under the UPDATE's row lock: nothing else can pause or
    # resume until the commit, and a job a later resume adds is not ours.
    pausing = await _live_jobs(session, run.id)
    await session.commit()
    if not getattr(paused, "rowcount", 0):
        raise ApiError("run.not_pausable", "Run finished before it could be paused.", 409)
    await _publish_status(run, RunStatus.paused)
    await _cancel_jobs(session, pausing)
    await session.refresh(run)
    return await _run_response(session, run)


@router.post("/runs/{run_id}/resume")
async def resume_run(run_id: uuid.UUID, user: CurrentUser, session: Session) -> RunResponse:
    run = await _resolve_run(session, run_id, user.id, Role.editor)
    if run.status != RunStatus.paused:
        raise ApiError("run.not_resumable", f"Run is {run.status.value}, not paused.", 409)
    await _project_dataset_version(session, run.dataset_version_id, run.project_id)
    queued = await session.execute(
        update(Run)
        .where(Run.id == run.id, Run.status == RunStatus.paused)
        .values(status=RunStatus.queued)
    )
    if not getattr(queued, "rowcount", 0):
        raise ApiError("run.not_resumable", "Run is no longer paused.", 409)
    # No commit of its own: enqueue_job's saves status and job together, or the
    # old job, still winding down, sees a queued run nobody owns and stops it.
    job = await jobs_service.enqueue_job(
        session,
        "training.run",
        {"run_id": str(run.id)},
        project_id=run.project_id,
        created_by=user.id,
        on_unqueued=_back_to_paused(run.id, run.project_id),
    )
    run.job_id = job.id
    session.add(run)
    await session.commit()
    await session.refresh(run)
    # A worker may have taken it already, and its "starting" must not be undone.
    if await session.scalar(select(Run.status).where(Run.id == run.id)) == RunStatus.queued:
        await _publish_status(run, RunStatus.queued)
    return await _run_response(session, run)


@router.get("/runs/{run_id}/metrics")
async def get_metrics(
    run_id: uuid.UUID,
    user: CurrentUser,
    session: Session,
    after_step: Annotated[int, Query(ge=0)] = 0,
) -> list[MetricSeries]:
    await _resolve_run(session, run_id, user.id, Role.viewer)
    rows = (
        await session.execute(
            select(RunMetric.split, RunMetric.name, RunMetric.step, RunMetric.value)
            .where(RunMetric.run_id == run_id, RunMetric.step > after_step)
            .order_by(RunMetric.step)
        )
    ).all()
    series: dict[tuple[str, str], MetricSeries] = {}
    for split, name, step, value in rows:
        key = (str(split), str(name))
        if key not in series:
            series[key] = MetricSeries(split=MetricSplit(split), name=name, points=[])
        series[key].points.append((step, value))
    return list(series.values())


@router.get("/runs/{run_id}/diagnosis")
async def get_diagnosis(
    run_id: uuid.UUID, user: CurrentUser, session: Session
) -> DiagnosisResponse:
    await _resolve_run(session, run_id, user.id, Role.viewer)
    diagnosis = await session.scalar(select(Diagnosis).where(Diagnosis.run_id == run_id))
    if diagnosis is None:
        raise ApiError(
            "resource.not_found",
            "No diagnosis yet — the run may not have failed, or analysis is pending.",
            404,
        )
    return DiagnosisResponse.model_validate(diagnosis)


@router.get("/runs/{run_id}/logs")
async def get_logs(
    run_id: uuid.UUID,
    user: CurrentUser,
    session: Session,
    after_seq: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=1000)] = 500,
) -> LogsResponse:
    await _resolve_run(session, run_id, user.id, Role.viewer)
    rows = (
        await session.scalars(
            select(RunLog)
            .where(RunLog.run_id == run_id, RunLog.seq > after_seq)
            .order_by(RunLog.seq)
            .limit(limit)
        )
    ).all()
    return LogsResponse(
        lines=[{"seq": r.seq, "stream": r.stream, "line": r.line} for r in rows],
        last_seq=rows[-1].seq if rows else after_seq,
    )
