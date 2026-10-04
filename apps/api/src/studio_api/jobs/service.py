"""Enqueue / inspect / cancel jobs. Dispatch happens after DB commit."""

import asyncio
import contextlib
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.errors import ApiError
from studio_api.events.service import emit
from studio_api.jobs.celery_app import QUEUES, celery_app
from studio_api.jobs.runtime import STALE_RUNNING_SECONDS, registered_kinds
from studio_api.models import Job, JobStatus
from studio_api.models.job import TERMINAL_STATUSES
from studio_api.settings import get_settings


def _queue_for(kind: str) -> str:
    queue = kind.split(".", 1)[0]
    if queue not in QUEUES:
        raise ApiError("validation.failed", f"Unknown job queue for kind {kind!r}.", 422)
    return queue


async def enqueue_job(
    session: AsyncSession,
    kind: str,
    args: dict[str, Any],
    project_id: uuid.UUID | None = None,
    created_by: uuid.UUID | None = None,
) -> Job:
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
    result = await asyncio.to_thread(
        execute_job.apply_async, args=(str(job.id),), queue=queue
    )
    job.celery_task_id = result.id
    session.add(job)
    await session.commit()
    await session.refresh(job)
    return job


async def get_job(session: AsyncSession, job_id: uuid.UUID) -> Job:
    job = await session.get(Job, job_id)
    if job is None:
        raise ApiError("resource.not_found", "Job not found.", 404)
    return job


async def cancel_job(session: AsyncSession, job: Job) -> Job:
    if job.status in TERMINAL_STATUSES:
        raise ApiError("resource.conflict", f"Job already {job.status.value}.", 409)
    job.status = JobStatus.cancelled
    job.finished_at = datetime.now(UTC)
    session.add(job)
    await session.commit()

    # Best effort: stop a still-queued task from being picked up.
    # Cancellation must not fail on broker hiccups.
    if job.celery_task_id and not get_settings().celery_eager:
        with contextlib.suppress(Exception):
            celery_app.control.revoke(job.celery_task_id)
    await session.refresh(job)
    return job


REAP_ERROR = (
    f"No heartbeat for over {STALE_RUNNING_SECONDS // 60} minutes — presumed stuck "
    "or its worker died without the broker noticing a lost task. Marked failed; retry it."
)


async def reap_stale_jobs(session: AsyncSession) -> list[uuid.UUID]:
    """R1.3 (NFR-3): a job whose worker crashes hard enough for the broker to
    notice gets redelivered and resumed (runtime.is_stale_running), but a
    worker that just hangs instead of crashing — stuck I/O, a deadlock, a
    visibility timeout that never fires — is never redelivered, since the
    broker still believes that worker holds the task. Nothing before this
    ever revisited a row like that again.

    This does NOT re-dispatch the job: a hung-but-not-actually-dead worker
    could still write to it later, and firing a second execute_job for the
    same job_id risks two attempts running concurrently (duplicate
    checkpoints, double-counted resources, racing status writes). Instead
    it marks the job failed outright, with the same atomic
    "only if still running, as of this check" UPDATE runtime._finish uses
    for every other terminal transition — so a worker that does wake up and
    write again right before this runs always wins the race rather than
    being silently overwritten afterwards.
    """
    cutoff = datetime.now(UTC) - timedelta(seconds=STALE_RUNNING_SECONDS)
    rows = await session.scalars(
        select(Job).where(Job.status == JobStatus.running, Job.updated_at < cutoff)
    )
    candidates = [(job.id, job.kind, job.project_id) for job in rows]

    reaped: list[uuid.UUID] = []
    for job_id, kind, project_id in candidates:
        result = await session.execute(
            update(Job)
            .where(Job.id == job_id, Job.status == JobStatus.running, Job.updated_at < cutoff)
            .values(status=JobStatus.failed, error=REAP_ERROR, finished_at=datetime.now(UTC))
        )
        if getattr(result, "rowcount", 0):
            reaped.append(job_id)
            if project_id is not None:
                await emit(
                    session,
                    event="job.status_changed",
                    project_id=project_id,
                    payload={"job_id": str(job_id), "kind": kind, "status": "failed"},
                )
    if reaped:
        await session.commit()
    return reaped
