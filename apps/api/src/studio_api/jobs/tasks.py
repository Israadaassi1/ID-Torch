"""The single generic Celery task: load the job row and run its handler."""

import asyncio
import uuid

from studio_api.jobs import runtime
from studio_api.jobs.celery_app import celery_app


@celery_app.task(name="studio.execute_job")  # type: ignore[untyped-decorator]  # celery has no stubs
def execute_job(job_id: str) -> None:
    # Celery workers are sync; each job gets a private event loop (see runtime).
    asyncio.run(runtime.execute(uuid.UUID(job_id)))
