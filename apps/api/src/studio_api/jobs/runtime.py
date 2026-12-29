"""Job execution runtime.

Handlers are async functions registered by kind:

    @job_handler("analysis.dataset_profile")
    async def profile(ctx: JobContext) -> None:
        await ctx.report_progress(0.5)
        if await ctx.is_cancelled():
            raise JobCancelled()

The wrapper owns every status transition of the job, closes out the job's
row if the handler leaves without doing so (jobs/abandoned.py), and
heartbeats while the handler runs; handlers are idempotent
(NFR-3: at-least-once execution) and communicate only via JobContext.

Runs inside Celery workers (sync world): each execution gets its own
event loop and a NullPool engine, so nothing is shared across loops.
"""

import asyncio
import contextlib
import logging
import threading
import traceback
import uuid
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from studio_api.events.service import project_channel, publish
from studio_api.jobs import abandoned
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
        # failed: the reaper gave up on this handler and closed out its row.
        return status in (JobStatus.cancelled, JobStatus.failed)


def _now() -> datetime:
    return datetime.now(UTC)


# R1.3 (NFR-3): task_acks_late + task_reject_on_worker_lost make the broker
# redeliver a job whose worker died before acking. An immediate redelivery finds
# the dead attempt's row still running with a fresh heartbeat, so it is dropped
# as a duplicate. The reaper (jobs/service.py) fails the job once it has gone
# this long without a heartbeat, and the user retries. Only a redelivery that
# arrives after that window, and before the reaper, resumes it. _heartbeating()
# bumps `updated_at` for as long as the handler runs, so a long epoch or export
# doesn't look like a dead worker.
STALE_RUNNING_SECONDS = 30 * 60
HEARTBEAT_SECONDS = 60


def is_stale_running(updated_at: datetime | None, now: datetime) -> bool:
    """True iff a `running` job's row is old enough that a redelivery of it
    should be treated as resuming a dead worker's task, not skipped as a
    duplicate of one still genuinely in flight elsewhere."""
    if updated_at is None:
        return False
    return (now - updated_at).total_seconds() > STALE_RUNNING_SECONDS


async def _beat(job_id: uuid.UUID) -> None:
    engine = create_async_engine(get_settings().database_url, poolclass=NullPool)
    try:
        async with engine.begin() as connection:
            # Never changes status. Cancelled too: a handler still winding down
            # is alive, and the reaper must be able to tell it from a dead one.
            await connection.execute(
                update(Job)
                .where(
                    Job.id == job_id,
                    Job.status.in_((JobStatus.running, JobStatus.cancelled)),
                )
                .values(updated_at=func.now())
            )
    finally:
        await engine.dispose()


@contextlib.contextmanager
def _heartbeating(job_id: uuid.UUID) -> Iterator[None]:
    """A thread with its own event loop, not a task: ingest and the leakage
    check do minutes of synchronous work on the handler's loop. It proves the
    process is alive, not that the handler is getting anywhere."""
    stop = threading.Event()

    def run() -> None:
        while not stop.wait(HEARTBEAT_SECONDS):
            try:
                asyncio.run(_beat(job_id))
            except Exception:  # noqa: BLE001 — a missed beat must not fail the job
                logger.warning(
                    "job heartbeat failed", extra={"extra_fields": {"job_id": str(job_id)}}
                )

    thread = threading.Thread(target=run, name=f"heartbeat-{job_id}", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=10)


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
            # Conditional: a cancel (which closes out the job's row) or a
            # second delivery may have got here since the read above. A queued
            # job is claimed on status alone, because enqueue_job writes
            # celery_task_id (bumping updated_at) after the message is out. A
            # stale takeover keeps the status, so only updated_at can tell that
            # nobody else has taken it or heartbeated since.
            claim = [Job.id == job_id, Job.status == job.status]
            if resuming_stale:
                claim.append(Job.updated_at == job.updated_at)
            claimed = await session.execute(
                update(Job)
                .where(*claim)
                .values(status=JobStatus.running, started_at=_now())
                .execution_options(synchronize_session=False)
            )
            await session.commit()
            if not getattr(claimed, "rowcount", 0):
                return
            kind, args, project_id = job.kind, dict(job.args), job.project_id

        if project_id is not None:
            await publish(
                project_channel(project_id),
                "job.status_changed",
                {"job_id": str(job_id), "kind": kind, "status": "running"},
            )

        ctx = JobContext(job_id=job_id, args=args, project_id=project_id, _sessions=sessions)
        try:
            with _heartbeating(job_id):
                await get_handler(kind)(ctx)
        except JobCancelled:
            await _finish(
                sessions, job_id, JobStatus.cancelled, None,
                kind=kind, project_id=project_id, args=args, reason="Cancelled.",
            )
            return
        except Exception as exc:  # noqa: BLE001 — job failures are data, not crashes
            detail = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=20)}"
            await _finish(
                sessions, job_id, JobStatus.failed, detail,
                kind=kind, project_id=project_id, args=args,
                reason=f"{type(exc).__name__}: {exc}",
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
    args: dict[str, Any] | None = None,
    reason: str = "",
) -> None:
    """Record the outcome. For a job that did not succeed its row is closed out
    in the same transaction, so a crash in between cannot strand the row."""
    values: dict[str, Any] = {"status": status, "error": error, "finished_at": _now()}
    if progress is not None:
        values["progress"] = progress
    async with sessions() as session:
        # Never resurrect a cancelled job with a success/failure status.
        result = await session.execute(
            update(Job).where(Job.id == job_id, Job.status == JobStatus.running).values(**values)
        )
        rowcount: int = getattr(result, "rowcount", 0)
        row_event = None
        if status != JobStatus.succeeded:
            # A no-op when the handler already recorded the outcome on its row.
            cancelled = status == JobStatus.cancelled or (
                await session.scalar(select(Job.status).where(Job.id == job_id))
                == JobStatus.cancelled
            )
            row_event = await abandoned.settle(
                session,
                job_id=job_id,
                kind=kind,
                args=args or {},
                project_id=project_id,
                cancelled=cancelled,
                reason=reason,
            )
        await session.commit()

        # Terminal transitions land in the activity feed (progress does not).
        job_event = (
            abandoned.job_status_event(job_id, kind, project_id, status.value)
            if rowcount
            else None
        )
        await abandoned.announce_safely(session, job_event, row_event)
