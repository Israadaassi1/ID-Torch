"""Scheduled recovery of assistant plans whose API process died. Plans run inside
a request, not in a job, so the job reaper does not see them. The conversation
routes recover on open too (agent/router.py)."""

import asyncio
import logging

from studio_api.jobs.celery_app import celery_app

logger = logging.getLogger("studio.agent")


@celery_app.task(name="studio.recover_stale_plans")  # type: ignore[untyped-decorator]
def recover_stale_plans_task() -> None:
    asyncio.run(_recover())


async def _recover() -> None:
    from studio_api.agent.orchestrator import recover_stale_plans
    from studio_api.datasets.ingest import _sessions

    engine, _ = _sessions()
    try:
        recovered = await recover_stale_plans(engine)
        if recovered:
            logger.warning("recovered %d interrupted plan(s)", recovered)
    finally:
        await engine.dispose()
