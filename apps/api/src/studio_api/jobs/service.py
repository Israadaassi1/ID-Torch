"""Enqueue / inspect / cancel jobs. Dispatch happens after DB commit."""

import asyncio
import contextlib
import logging
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.errors import ApiError
from studio_api.jobs import abandoned
from studio_api.jobs.celery_app import QUEUES, celery_app
from studio_api.jobs.runtime import STALE_RUNNING_SECONDS, registered_kinds
from studio_api.models import Job, JobStatus
from studio_api.models.job import TERMINAL_STATUSES
from studio_api.settings import get_settings

logger = logging.getLogger("studio.jobs")


def _queue_for(kind: str) -> str:
    queue = kind.split(".", 1)[0]
    if queue not in QUEUES:
        raise ApiError("validation.failed", f"Unknown job queue for kind {kind!r}.", 422)
    return queue


# Moves a job's row and returns what to announce once that is committed.
Settle = Callable[[AsyncSession], Awaitable[abandoned.Announce | None]]


async def enqueue_job(
    session: AsyncSession,
    kind: str,
    args: dict[str, Any],
    project_id: uuid.UUID | None = None,
    created_by: uuid.UUID | None = None,
    on_unqueued: Settle | None = None,
) -> Job:
    """If the broker cannot take the job it is failed and so is its row, unless
    `on_unqueued` puts the row somewhere better (same transaction)."""
    if kind not in registered_kinds():
        raise ApiError("validation.failed", f"Unknown job kind {kind!r}.", 422)
    queue = _queue_for(kind)

    job = Job(
        project_id=project_id,
        created_by=created_by,
        kind=kind,
        queue=queue,
        args=args,
    )
    session.add(job)
    await session.commit()
    await session.refresh(job)

    # Import here to avoid a circular import at module load.
    from studio_api.jobs.tasks import execute_job

    # apply_async can block (broker IO) — and in eager test mode it runs the
    # whole job synchronously. Either way it must not run on the event loop.
    try:
        result = await asyncio.to_thread(
            execute_job.apply_async, args=(str(job.id),), queue=queue
        )
    except Exception as exc:
        logger.warning("could not queue job %s", job.id, exc_info=True)
        if await _fail_queued(
            session, job.id, kind, args, project_id,
            "Could not queue the job: the task broker is unavailable.",
            on_unqueued,
        ):
            raise ApiError(
                "jobs.unavailable",
                "The job queue is unavailable. Try again shortly.",
                503,
                {"job_id": str(job.id)},
            ) from exc
        await session.refresh(job)  # a worker got the message after all
        return job
    job.celery_task_id = result.id
    session.add(job)
    await session.commit()
    await session.refresh(job)
    return job


async def _fail_queued(
    session: AsyncSession,
    job_id: uuid.UUID,
    kind: str,
    args: dict[str, Any],
    project_id: uuid.UUID | None,
    reason: str,
    on_unqueued: Settle | None = None,
) -> bool:
    """Fail a job no worker has claimed, and close out its row. False if a
    worker (or a cancel) got there first."""
    result = await session.execute(
        update(Job)
        .where(Job.id == job_id, Job.status == JobStatus.queued)
        .values(status=JobStatus.failed, error=reason, finished_at=datetime.now(UTC))
    )
    if not getattr(result, "rowcount", 0):
        await session.rollback()
        return False
    if on_unqueued is not None:
        row_event = await on_unqueued(session)
    else:
        row_event = await abandoned.settle(
            session,
            job_id=job_id,
            kind=kind,
            args=args,
            project_id=project_id,
            cancelled=False,
            reason=reason,
        )
    await session.commit()
    await abandoned.announce_safely(
        session, abandoned.job_status_event(job_id, kind, project_id, "failed"), row_event
    )
    return True


async def get_job(session: AsyncSession, job_id: uuid.UUID) -> Job:
    job = await session.get(Job, job_id)
    if job is None:
        raise ApiError("resource.not_found", "Job not found.", 404)
    return job


async def cancel_job(session: AsyncSession, job: Job) -> Job:
    if job.status in TERMINAL_STATUSES:
        raise ApiError("resource.conflict", f"Job already {job.status.value}.", 409)
    job_id, kind, args, project_id = job.id, job.kind, dict(job.args), job.project_id

    async def cancel_if(status: JobStatus) -> bool:
        result = await session.execute(
            update(Job)
            .where(Job.id == job_id, Job.status == status)
            .values(status=JobStatus.cancelled, finished_at=datetime.now(UTC))
        )
        return bool(getattr(result, "rowcount", 0))

    announce = None
    if await cancel_if(JobStatus.queued):
        # No handler will ever run for it, so close out its row here.
        announce = await abandoned.settle(
            session,
            job_id=job_id,
            kind=kind,
            args=args,
            project_id=project_id,
            cancelled=True,
            reason="Cancelled before it started.",
        )
    elif not await cancel_if(JobStatus.running):
        raise ApiError("resource.conflict", "Job already finished.", 409)
    await session.commit()
    await abandoned.announce_safely(session, announce)

    # Best effort: stop a still-queued task from being picked up.
    # Cancellation must not fail on broker hiccups.
    if job.celery_task_id and not get_settings().celery_eager:
        with contextlib.suppress(Exception):
            celery_app.control.revoke(job.celery_task_id)
    await session.refresh(job)
    return job


REQUEUE_AFTER_SECONDS = 30 * 60
QUEUE_IDLE_SECONDS = 60 * 60
QUEUE_GIVE_UP_SECONDS = 24 * 60 * 60

LOST_ERROR = (
    f"Still queued after {QUEUE_GIVE_UP_SECONDS // 3600} hours with no worker taking jobs "
    "from its queue. Marked failed; retry it once a worker is running."
)

REAP_ERROR = (
    f"No heartbeat for over {STALE_RUNNING_SECONDS // 60} minutes — presumed stuck "
    "or its worker died without the broker noticing a lost task. Marked failed; retry it."
)


async def reap_stale_jobs(session: AsyncSession) -> list[uuid.UUID]:
    """R1.3 (NFR-3): a job whose worker died is redelivered at once, while its
    heartbeat still looks fresh, so the redelivery is dropped as a duplicate
    (runtime.execute). A worker that hangs as a whole is never redelivered,
    since the broker believes it still holds the task. This closes out both.

    This does NOT re-dispatch the job: a hung-but-not-actually-dead worker
    could still write to it later, and firing a second execute_job for the
    same job_id risks two attempts running concurrently (duplicate
    checkpoints, double-counted resources, racing status writes). Instead
    it marks the job failed outright, with the same atomic
    "only if still running, as of this check" UPDATE runtime._finish uses
    for every other terminal transition — so a worker that does wake up and
    write again right before this runs always wins the race rather than
    being silently overwritten afterwards.

    The row the job was driving is closed out in the same transaction
    (jobs/abandoned.py). So is the row of a cancelled job whose worker died
    before acting on the cancel; those are not in the returned ids.
    """
    cutoff = datetime.now(UTC) - timedelta(seconds=STALE_RUNNING_SECONDS)
    columns = (Job.id, Job.kind, Job.args, Job.project_id)
    candidates = (
        await session.execute(
            select(*columns).where(Job.status == JobStatus.running, Job.updated_at < cutoff)
        )
    ).all()
    # The heartbeat covers cancelled jobs too, so a stale one has no handler
    # left. Bounded to a day: older cancellations have been seen already.
    orphaned = (
        await session.execute(
            select(*columns).where(
                Job.status == JobStatus.cancelled,
                Job.updated_at < cutoff,
                Job.finished_at > datetime.now(UTC) - timedelta(days=1),
            )
        )
    ).all()

    reaped: list[uuid.UUID] = []
    for job_id, kind, args, project_id in candidates:
        result = await session.execute(
            update(Job)
            .where(Job.id == job_id, Job.status == JobStatus.running, Job.updated_at < cutoff)
            .values(status=JobStatus.failed, error=REAP_ERROR, finished_at=datetime.now(UTC))
        )
        if not getattr(result, "rowcount", 0):
            continue
        reaped.append(job_id)
        announce = await abandoned.settle(
            session,
            job_id=job_id,
            kind=kind,
            args=args,
            project_id=project_id,
            cancelled=False,
            reason=REAP_ERROR,
        )
        await session.commit()
        await abandoned.announce_safely(
            session,
            abandoned.job_status_event(job_id, kind, project_id, "failed"),
            announce,
        )

    for job_id, kind, args, project_id in orphaned:
        announce = await abandoned.settle(
            session,
            job_id=job_id,
            kind=kind,
            args=args,
            project_id=project_id,
            cancelled=True,
            reason="Cancelled, and the worker stopped before it could finish up.",
            idle_since=cutoff,
        )
        await session.commit()
        await abandoned.announce_safely(session, announce)
    reaped += await _recover_queued(session)
    return reaped


async def _recover_queued(session: AsyncSession) -> list[uuid.UUID]:
    """A message lost altogether (broker flushed, task acked without running)
    leaves its job `queued` for good. Send it again: a duplicate is harmless,
    only one delivery can claim the job. Each send bumps updated_at, so a job
    is re-sent once per interval, not on every pass.

    Give up only when the job is very old *and* its queue shows no sign of
    life. A long backlog behind busy workers is healthy and never failed."""
    from studio_api.jobs.tasks import execute_job

    now = datetime.now(UTC)
    resend_before = now - timedelta(seconds=REQUEUE_AFTER_SECONDS)
    waiting = (
        await session.execute(
            select(Job.id, Job.kind, Job.args, Job.project_id, Job.queue, Job.created_at).where(
                Job.status == JobStatus.queued, Job.updated_at < resend_before
            )
        )
    ).all()
    if not waiting:
        return []
    alive = set(
        await session.scalars(
            select(Job.queue)
            .where(
                (Job.status == JobStatus.running)
                | (Job.started_at > now - timedelta(seconds=QUEUE_IDLE_SECONDS))
            )
            .distinct()
        )
    )

    given_up: list[uuid.UUID] = []
    for job_id, kind, args, project_id, queue, created_at in waiting:
        if queue not in alive and created_at < now - timedelta(seconds=QUEUE_GIVE_UP_SECONDS):
            if await _fail_queued(session, job_id, kind, args, project_id, LOST_ERROR):
                given_up.append(job_id)
            continue
        result = await session.execute(
            update(Job)
            .where(
                Job.id == job_id,
                Job.status == JobStatus.queued,
                Job.updated_at < resend_before,
            )
            .values(updated_at=now)
        )
        await session.commit()
        if not getattr(result, "rowcount", 0):
            continue
        try:
            await asyncio.to_thread(execute_job.apply_async, args=(str(job_id),), queue=queue)
        except Exception:  # noqa: BLE001 — broker still down; the next interval retries
            logger.warning("could not re-send job %s", job_id, exc_info=True)
    return given_up
