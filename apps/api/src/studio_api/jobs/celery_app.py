"""Celery application (docs/02-architecture.md §2.4).

Queues are fleets: `training` (GPU), `analysis` (CPU), `build` (docker/exports).
A worker binds to one queue:  celery -A studio_api.jobs.celery_app worker -Q analysis
The schedule below also needs a beat process:  celery -A studio_api.jobs.celery_app beat
"""

from celery import Celery
from celery.schedules import crontab

from studio_api.settings import get_settings

QUEUES = ("training", "analysis", "build")

_settings = get_settings()

celery_app = Celery("studio", broker=_settings.redis_url)

celery_app.conf.update(
    # Our own `jobs` table is the source of truth for status/results.
    result_backend=None,
    task_ignore_result=True,
    # Reliability (NFR-3): ack after completion so a killed worker requeues.
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    # Tests run tasks inline without a broker.
    task_always_eager=_settings.celery_eager,
    task_default_queue="analysis",
    broker_connection_retry_on_startup=True,
    # Modules imported by workers so job handlers register (studio_api.datasets
    # imports its ingest module; add future handler packages here).
    imports=(
        "studio_api.jobs.tasks",
        "studio_api.jobs.scheduler",
        "studio_api.datasets",
        "studio_api.training",
        "studio_api.deploy",
        "studio_api.monitor",
        "studio_api.hpo",
        "studio_api.explain",
        "studio_api.projects.scheduler",
    ),
    # R6.1: nothing scheduled a drift check before this — only the Deploy
    # page's manual button did. Runs on the hour for every deployment
    # currently serving traffic (studio_api.monitor.scheduler).
    # R7.3: nothing ever hard-deleted a project past its 30-day soft-delete
    # grace period before this (studio_api.projects.scheduler). Runs once a
    # day, off-peak, since it's pure cleanup with no urgency.
    # R1.3: a job stuck in `running` with a worker that hung rather than
    # crashed is never redelivered by the broker, so nothing before this
    # ever revisited it (studio_api.jobs.scheduler). Runs every 10 minutes
    # so a stuck job is caught soon after it crosses the 30-minute
    # staleness threshold, not an arbitrary amount of time afterwards.
    beat_schedule={
        "drift-checks-hourly": {
            "task": "studio.schedule_drift_checks",
            "schedule": crontab(minute=0),
        },
        "project-purge-daily": {
            "task": "studio.purge_deleted_projects",
            "schedule": crontab(hour=3, minute=0),
        },
        "reap-stale-jobs": {
            "task": "studio.reap_stale_jobs",
            "schedule": crontab(minute="*/10"),
        },
    },
)
