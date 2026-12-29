"""Scheduled drift and serving-alert checks (R6.1, R6.3, FR-14.3, FR-14.4).

Before this, `analysis.drift_check` only ever ran from the Deploy page's
manual "Check drift now" button (`monitor/router.py::trigger_drift`) —
nothing scheduled it, so an endpoint nobody happened to click on could drift
indefinitely without an alert. Celery beat now fires this hourly for every
deployment currently serving traffic; `_run_drift` itself already no-ops
when there isn't enough recent traffic to say anything meaningful. The same
hourly tick also enqueues `analysis.serving_alert_check` (R6.3: latency/
error-rate threshold alerts) for the same targets — one scheduler for both,
since "is this deployment currently serving traffic worth checking" is
exactly the same question either check needs answered first."""

import asyncio

from sqlalchemy import select

from studio_api.deploy.service import SERVING_STATUSES
from studio_api.jobs import service as jobs_service
from studio_api.jobs.celery_app import celery_app
from studio_api.models import Deployment, DeployStatus

# building has no live traffic yet; stopped/failed have none any more.
_MONITORED_STATUSES = (*SERVING_STATUSES, DeployStatus.degraded)


@celery_app.task(name="studio.schedule_drift_checks")  # type: ignore[untyped-decorator]
def schedule_drift_checks() -> None:
    # Celery beat runs this sync, on its own schedule tick — not tied to any
    # request's event loop, so it gets a private one like every other task.
    asyncio.run(_schedule_drift_checks())


async def _schedule_drift_checks() -> None:
    from studio_api.datasets.ingest import _sessions

    engine, sessions = _sessions()
    try:
        async with sessions() as session:
            targets = (
                await session.execute(
                    select(Deployment.id, Deployment.project_id).where(
                        Deployment.status.in_(_MONITORED_STATUSES),
                        Deployment.active_build_id.is_not(None),
                    )
                )
            ).all()
        # One enqueue_job call commits its own Job row; running them against
        # separate sessions keeps one deployment's enqueue failure from
        # rolling back another's in the same transaction.
        for deployment_id, project_id in targets:
            for job_kind in ("analysis.drift_check", "analysis.serving_alert_check"):
                async with sessions() as session:
                    await jobs_service.enqueue_job(
                        session,
                        job_kind,
                        {"deployment_id": str(deployment_id)},
                        project_id=project_id,
                        created_by=None,
                    )
    finally:
        await engine.dispose()
