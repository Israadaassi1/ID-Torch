"""Scheduled stale-job reaper (R1.3, NFR-3).

See `jobs/service.py`'s `reap_stale_jobs` for why this marks a stuck job
failed instead of re-dispatching it. Celery beat runs this well inside the
30-minute staleness window so detection latency stays bounded."""

import asyncio
import logging

from studio_api.jobs.celery_app import celery_app
from studio_api.jobs.service import reap_stale_jobs

logger = logging.getLogger("studio.jobs")


@celery_app.task(name="studio.reap_stale_jobs")  # type: ignore[untyped-decorator]
def reap_stale_jobs_task() -> None:
    # Celery beat runs this sync, on its own schedule tick — not tied to any
    # request's event loop, so it gets a private one like every other task.
    asyncio.run(_reap_stale_jobs())


async def _reap_stale_jobs() -> None:
    from studio_api.datasets.ingest import _sessions

    engine, sessions = _sessions()
    try:
        async with sessions() as session:
            reaped = await reap_stale_jobs(session)
        if reaped:
            logger.warning(
                "reaped %d stuck job(s) with no heartbeat",
                len(reaped),
                extra={"extra_fields": {"job_ids": [str(j) for j in reaped]}},
            )
    finally:
        await engine.dispose()
