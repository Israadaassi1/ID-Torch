"""Enqueue / inspect / cancel jobs. Dispatch happens after DB commit."""

import asyncio
import contextlib
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.errors import ApiError
from studio_api.jobs.celery_app import QUEUES, celery_app
from studio_api.jobs.runtime import registered_kinds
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
