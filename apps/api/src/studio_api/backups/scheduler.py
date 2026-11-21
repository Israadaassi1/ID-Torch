"""Scheduled daily DB backup (R1.4, NFR-3). Nothing backed up the database
before this — the deploy/training/explain subprocess seams all had degrade
modes for a missing dependency; a lost database did not."""

import asyncio
import logging

from studio_api.backups.service import run_daily_backup
from studio_api.jobs.celery_app import celery_app

logger = logging.getLogger("studio.backups")


@celery_app.task(name="studio.daily_db_backup")  # type: ignore[untyped-decorator]
def daily_db_backup_task() -> None:
    # Celery beat runs this sync, on its own schedule tick — not tied to any
    # request's event loop, so it gets a private one like every other task.
    asyncio.run(_run())


async def _run() -> None:
    try:
        key = await run_daily_backup()
        logger.info("daily DB backup uploaded", extra={"extra_fields": {"key": key}})
    except Exception:  # noqa: BLE001 — a failed backup must never crash beat
        logger.exception("daily DB backup failed")
