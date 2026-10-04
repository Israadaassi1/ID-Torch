"""Scheduled project purge (R7.3, FR-1.4).

Before this, `soft_delete_project` (projects/service.py) only ever set
`deleted_at` — nothing ever hard-deleted a project once its 30-day grace
period elapsed, so a "deleted" project's data lived on indefinitely.
Celery beat now runs the purge once a day."""

import asyncio
import logging

from studio_api.jobs.celery_app import celery_app
from studio_api.projects.service import purge_deleted_projects

logger = logging.getLogger("studio.projects")


@celery_app.task(name="studio.purge_deleted_projects")  # type: ignore[untyped-decorator]
def purge_deleted_projects_task() -> None:
    # Celery beat runs this sync, on its own schedule tick — not tied to any
    # request's event loop, so it gets a private one like every other task.
    asyncio.run(_purge_deleted_projects())


async def _purge_deleted_projects() -> None:
    from studio_api.datasets.ingest import _sessions

    engine, sessions = _sessions()
    try:
        async with sessions() as session:
            purged = await purge_deleted_projects(session)
        if purged:
            logger.warning(
                "purged %d soft-deleted project(s) past the 30-day grace period",
                len(purged),
                extra={"extra_fields": {"project_ids": [str(p) for p in purged]}},
            )
    finally:
        await engine.dispose()
