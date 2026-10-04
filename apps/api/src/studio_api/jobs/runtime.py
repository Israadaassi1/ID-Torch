"""Job execution runtime.

Handlers are async functions registered by kind:

    @job_handler("analysis.dataset_profile")
    async def profile(ctx: JobContext) -> None:
        await ctx.report_progress(0.5)
        if await ctx.is_cancelled():
            raise JobCancelled()

The wrapper owns every status transition; handlers are idempotent
(NFR-3: at-least-once execution) and communicate only via JobContext.

Runs inside Celery workers (sync world): each execution gets its own
event loop and a NullPool engine, so nothing is shared across loops.
"""

import logging
import traceback
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from studio_api.events.service import emit, project_channel, publish
from studio_api.models import Job, JobStatus
from studio_api.settings import get_settings

logger = logging.getLogger("studio.jobs")

JobHandler = Callable[["JobContext"], Awaitable[None]]

_registry: dict[str, JobHandler] = {}


class JobCancelled(Exception):
    """Raised by handlers when they observe a cancellation request."""


def job_handler(kind: str) -> Callable[[JobHandler], JobHandler]:
    if "." not in kind:
        raise ValueError(f"Job kind must be namespaced 'queue.name', got {kind!r}")

    def decorator(fn: JobHandler) -> JobHandler:
        _registry[kind] = fn
        return fn

    return decorator


def get_handler(kind: str) -> JobHandler:
    if kind not in _registry:
        raise KeyError(f"No handler registered for job kind {kind!r}")
    return _registry[kind]


def registered_kinds() -> set[str]:
    return set(_registry)


@dataclass
class JobContext:
    job_id: uuid.UUID
    args: dict[str, Any]
    project_id: uuid.UUID | None
    _sessions: async_sessionmaker[AsyncSession]

    async def report_progress(self, fraction: float) -> None:
        fraction = min(max(fraction, 0.0), 1.0)
        async with self._sessions() as session:
            await session.execute(
                update(Job).where(Job.id == self.job_id).values(progress=fraction)
            )
            await session.commit()
        if self.project_id is not None:
            await publish(
                project_channel(self.project_id),
                "job.progress",
                {"job_id": str(self.job_id), "progress": fraction},
            )

    async def is_cancelled(self) -> bool:
        async with self._sessions() as session:
            status = await session.scalar(select(Job.status).where(Job.id == self.job_id))
        return status == JobStatus.cancelled


def _now() -> datetime:
    return datetime.now(UTC)


# R1.3 (NFR-3): celery_app.py already sets task_acks_late + task_reject_on_
# worker_lost, so the broker redelivers a job whose worker died before
# acking — but the job's own row is left at status=running from the dead
# attempt, and would otherwise be skipped as if it were a duplicate of a
# still-live one. A row that's sat in `running` this long without a heartbeat
# (every report_progress() call bumps `updated_at`) is presumed dead.
STALE_RUNNING_SECONDS = 30 * 60


def is_stale_running(updated_at: datetime | None, now: datetime) -> bool:
    """True iff a `running` job's row is old enough that a redelivery of it
    should be treated as resuming a dead worker's task, not skipped as a
    duplicate of one still genuinely in flight elsewhere."""
    if updated_at is None:
        return False
    return (now - updated_at).total_seconds() > STALE_RUNNING_SECONDS


async def execute(job_id: uuid.UUID) -> None:
    engine: AsyncEngine = create_async_engine(get_settings().database_url, poolclass=NullPool)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with sessions() as session:
            job = await session.get(Job, job_id)
            if job is None:
                logger.error("job not found", extra={"extra_fields": {"job_id": str(job_id)}})
                return
            resuming_stale = job.status == JobStatus.running and is_stale_running(
                job.updated_at, _now()
            )
            if job.status != JobStatus.queued and not resuming_stale:
                # Cancelled before start, a duplicate delivery of a finished
                # job, or of one genuinely still running elsewhere
                # (at-least-once semantics) — nothing to do.
                return
            if resuming_stale:
                logger.warning(
                    "resuming a stale running job (presumed dead worker)",
                    extra={"extra_fields": {"job_id": str(job_id)}},
                )
            job.status = JobStatus.running
            job.started_at = _now()
            session.add(job)
            await session.commit()
            kind, args, project_id = job.kind, dict(job.args), job.project_id

        if project_id is not None:
            await publish(
                project_channel(project_id),
                "job.status_changed",
                {"job_id": str(job_id), "kind": kind, "status": "running"},
            )

        ctx = JobContext(job_id=job_id, args=args, project_id=project_id, _sessions=sessions)
        try:
            await get_handler(kind)(ctx)
        except JobCancelled:
            await _finish(
                sessions, job_id, JobStatus.cancelled, None, kind=kind, project_id=project_id
            )
            return
        except Exception as exc:  # noqa: BLE001 — job failures are data, not crashes
            detail = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=20)}"
            await _finish(
                sessions, job_id, JobStatus.failed, detail, kind=kind, project_id=project_id
            )
            logger.warning(
                "job failed",
                extra={"extra_fields": {"job_id": str(job_id), "kind": kind}},
            )
            return
        await _finish(
            sessions,
            job_id,
            JobStatus.succeeded,
            None,
            progress=1.0,
            kind=kind,
            project_id=project_id,
        )
    finally:
        await engine.dispose()


async def _finish(
    sessions: async_sessionmaker[AsyncSession],
    job_id: uuid.UUID,
    status: JobStatus,
    error: str | None,
    progress: float | None = None,
    kind: str = "",
    project_id: uuid.UUID | None = None,
) -> None:
    values: dict[str, Any] = {"status": status, "error": error, "finished_at": _now()}
    if progress is not None:
        values["progress"] = progress
    async with sessions() as session:
        # Never resurrect a cancelled job with a success/failure status.
        result = await session.execute(
            update(Job).where(Job.id == job_id, Job.status == JobStatus.running).values(**values)
        )
        await session.commit()

        # Terminal transitions land in the activity feed (progress does not).
        rowcount: int = getattr(result, "rowcount", 0)
        if rowcount and project_id is not None:
            await emit(
                session,
                event="job.status_changed",
                project_id=project_id,
                payload={"job_id": str(job_id), "kind": kind, "status": status.value},
            )
