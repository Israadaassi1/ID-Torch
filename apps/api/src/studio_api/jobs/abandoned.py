"""Close out the row a job was driving when its handler never will: the worker
died, the job was cancelled before it started, or an exception got past the
handler. Without this the row says "running" forever.

Every write is a conditional UPDATE that only matches a non-terminal row no
other live job is working on, so a finished, paused or since-relaunched row is
never touched. Nothing here commits: the caller does, together with the job's
own status change, and then awaits the returned announcement.

Kinds that are absent (split_leakage, dataset_report, drift_check,
serving_alert_check, diagnose_run) drive no row with a status.
"""

import logging
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import exists, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased
from sqlalchemy.sql import ColumnElement

from studio_api.events.service import emit, project_channel, publish
from studio_api.models import (
    BuildStatus,
    DatasetVersion,
    Deployment,
    DeploymentBuild,
    DeployStatus,
    Explanation,
    ExplanationStatus,
    HpoStudy,
    Job,
    JobStatus,
    Run,
    RunStatus,
    StudyStatus,
    VersionStatus,
)

logger = logging.getLogger("studio.jobs")

Announce = Callable[[AsyncSession], Awaitable[None]]


@dataclass
class _Abandoned:
    job_id: uuid.UUID
    kind: str
    project_id: uuid.UUID | None
    row_id: uuid.UUID
    unclaimed: ColumnElement[bool]  # no other queued/running job targets the row
    cancelled: bool
    reason: str
    idle_since: datetime | None


async def _run(session: AsyncSession, job: _Abandoned) -> Announce | None:
    status = RunStatus.stopped if job.cancelled else RunStatus.failed
    values: dict[str, Any] = {"status": status, "finished_at": datetime.now(UTC)}
    if not job.cancelled:
        values["failure"] = {"exit_code": "job_failed", "tail": job.reason.splitlines()[-20:]}
    conditions = [
        Run.id == job.row_id,
        Run.status.in_((RunStatus.queued, RunStatus.starting, RunStatus.running)),
        job.unclaimed,
    ]
    if job.idle_since is not None:
        conditions.append(Run.updated_at < job.idle_since)
    project_id = await session.scalar(
        update(Run)
        .where(*conditions)
        .values(**values)
        .returning(Run.project_id)
        .execution_options(synchronize_session=False)
    )
    if project_id is None:
        return None

    async def announce(_session: AsyncSession) -> None:
        await publish(
            project_channel(project_id),
            "run.status",
            {"run_id": str(job.row_id), "status": status.value},
        )

    return announce


async def _study(session: AsyncSession, job: _Abandoned) -> Announce | None:
    # As in _run: a retry reuses the row, "queued" before its job exists.
    unchanged = [] if job.idle_since is None else [HpoStudy.updated_at < job.idle_since]
    # What to say depends on whether the sweep had started.
    for status, summary in (
        (StudyStatus.queued, "Sweep cancelled before it started."),
        (StudyStatus.running, "Sweep cancelled before it could finish."),
    ):
        row = (
            await session.execute(
                update(HpoStudy)
                .where(
                    HpoStudy.id == job.row_id,
                    HpoStudy.status == status,
                    job.unclaimed,
                    *unchanged,
                )
                .values(
                    status=StudyStatus.failed,
                    summary_md=summary if job.cancelled else f"Study failed: {job.reason}",
                )
                .returning(HpoStudy.project_id, HpoStudy.best_value)
                .execution_options(synchronize_session=False)
            )
        ).first()
        if row is not None:
            break
    else:
        return None
    project_id, best_value = row

    async def announce(_session: AsyncSession) -> None:
        await emit(
            None,
            event="hpo.failed",
            project_id=project_id,
            payload={"study_id": str(job.row_id), "best_value": best_value},
            record_activity=False,
        )

    return announce


async def _build(session: AsyncSession, job: _Abandoned) -> Announce | None:
    # Deployment before build, the order rollback and the cutover lock in.
    await session.execute(
        select(Deployment.id)
        .join(DeploymentBuild, DeploymentBuild.deployment_id == Deployment.id)
        .where(DeploymentBuild.id == job.row_id)
        .with_for_update(of=Deployment)
    )
    row = (
        await session.execute(
            update(DeploymentBuild)
            .where(
                DeploymentBuild.id == job.row_id,
                DeploymentBuild.status.in_(
                    (BuildStatus.queued, BuildStatus.building, BuildStatus.testing)
                ),
                job.unclaimed,
            )
            .values(status=BuildStatus.failed, error=job.reason[:2000])
            .returning(DeploymentBuild.deployment_id, DeploymentBuild.created_at)
            .execution_options(synchronize_session=False)
        )
    ).first()
    if row is None:
        return None
    deployment_id, created_at = row
    await release_deployment(session, deployment_id, created_at)
    project_id = await session.scalar(
        select(Deployment.project_id).where(Deployment.id == deployment_id)
    )
    if project_id is None:
        return None

    async def announce(_session: AsyncSession) -> None:
        await emit(
            None,
            event="deployment.status_changed",
            project_id=project_id,
            payload={"deployment_id": str(deployment_id), "status": "build_failed"},
            record_activity=False,
        )

    return announce


async def release_deployment(
    session: AsyncSession, deployment_id: uuid.UUID, created_at: datetime
) -> None:
    """Take a deployment out of building/deploying after the build made at
    `created_at` ended without activating, unless a newer one is in flight.
    A stopped deployment stays stopped. The caller commits."""
    newer = aliased(DeploymentBuild)
    superseded = exists().where(
        newer.deployment_id == deployment_id,
        newer.created_at > created_at,
        newer.status.in_((BuildStatus.queued, BuildStatus.building, BuildStatus.testing)),
    )
    never_served = Deployment.active_build_id.is_(None)
    serving = Deployment.active_build_id.is_not(None)
    both = (DeployStatus.building, DeployStatus.deploying)
    for has_build, before, after in (
        (never_served, both, DeployStatus.failed),
        (serving, (DeployStatus.deploying,), DeployStatus.healthy),
        # "building" with a build to serve: a stopped endpoint being redeployed
        # (service.redeploy). It was not serving, so it goes back to stopped.
        (serving, (DeployStatus.building,), DeployStatus.stopped),
    ):
        await session.execute(
            update(Deployment)
            .where(
                Deployment.id == deployment_id,
                Deployment.status.in_(before),
                has_build,
                ~superseded,
            )
            .values(status=after)
            .execution_options(synchronize_session=False)
        )


async def _explanation(session: AsyncSession, job: _Abandoned) -> Announce | None:
    await session.execute(
        update(Explanation)
        .where(
            Explanation.id == job.row_id,
            Explanation.status == ExplanationStatus.running,
            job.unclaimed,
        )
        .values(status=ExplanationStatus.failed, error=job.reason)
        .execution_options(synchronize_session=False)
    )
    return None  # the handler announces nothing either


async def _dataset_version(session: AsyncSession, job: _Abandoned) -> Announce | None:
    updated = await session.scalar(
        update(DatasetVersion)
        .where(
            DatasetVersion.id == job.row_id,
            DatasetVersion.status.in_((VersionStatus.uploading, VersionStatus.processing)),
            job.unclaimed,
        )
        .values(status=VersionStatus.failed, error=job.reason[:2000])
        .returning(DatasetVersion.id)
        .execution_options(synchronize_session=False)
    )
    project_id = job.project_id
    # Only ingest announces version status; the fetch handlers never do.
    if updated is None or project_id is None or job.kind != "analysis.dataset_ingest":
        return None

    async def announce(session: AsyncSession) -> None:
        await emit(
            session,
            event="dataset.version_status",
            project_id=project_id,
            payload={"dataset_version_id": str(job.row_id), "status": "failed"},
        )

    return announce


_DATASET_KINDS = (
    "analysis.dataset_ingest",
    "analysis.dataset_fetch_url",
    "analysis.dataset_fetch_torchvision",
    "analysis.dataset_fetch_huggingface",
)

# kind -> (job.args key naming the row, kinds that drive that row, settler)
_OWNERS: dict[
    str,
    tuple[str, tuple[str, ...], Callable[[AsyncSession, _Abandoned], Awaitable[Announce | None]]],
] = {
    "training.run": ("run_id", ("training.run",), _run),
    "training.hpo_study": ("study_id", ("training.hpo_study",), _study),
    "build.deployment": ("build_id", ("build.deployment",), _build),
    "analysis.explain": ("explanation_id", ("analysis.explain",), _explanation),
    **{kind: ("dataset_version_id", _DATASET_KINDS, _dataset_version) for kind in _DATASET_KINDS},
}


async def announce_safely(session: AsyncSession, *announcements: Announce | None) -> None:
    """Send post-commit events. The outcome is already recorded, so one that
    cannot be sent is logged and neither undoes it nor blocks the next."""
    for announce in announcements:
        if announce is None:
            continue
        try:
            await announce(session)
        except Exception:  # noqa: BLE001 — events are best-effort after commit
            logger.warning("job event could not be sent", exc_info=True)
            await session.rollback()


def job_status_event(
    job_id: uuid.UUID, kind: str, project_id: uuid.UUID | None, status: str
) -> Announce | None:
    if project_id is None:
        return None

    async def announce(session: AsyncSession) -> None:
        await emit(
            session,
            event="job.status_changed",
            project_id=project_id,
            payload={"job_id": str(job_id), "kind": kind, "status": status},
        )

    return announce


async def settle(
    session: AsyncSession,
    *,
    job_id: uuid.UUID,
    kind: str,
    args: dict[str, Any],
    project_id: uuid.UUID | None,
    cancelled: bool,
    reason: str,
    idle_since: datetime | None = None,
) -> Announce | None:
    """Move the job's row to failed (or, for a cancelled job, its stopped
    state). Returns what to await after committing, if anything.

    `idle_since`, for a long-finished job: leave a run changed after it alone.
    A run is the one row a later job reuses (resume), and it reads "queued"
    for a moment before that job exists."""
    owner = _OWNERS.get(kind)
    if owner is None:
        return None
    key, kinds, settler = owner
    try:
        row_id = uuid.UUID(str(args.get(key)))
    except ValueError:
        return None
    other = aliased(Job)
    unclaimed = ~exists().where(
        other.id != job_id,
        other.kind.in_(kinds),
        other.status.in_((JobStatus.queued, JobStatus.running)),
        other.args[key].astext == str(args[key]),
    )
    return await settler(
        session,
        _Abandoned(job_id, kind, project_id, row_id, unclaimed, cancelled, reason, idle_since),
    )
