"""Celery application (docs/02-architecture.md §2.4).

Queues are fleets: `training` (GPU), `analysis` (CPU), `build` (docker/exports).
A worker binds to one queue:  celery -A studio_api.jobs.celery_app worker -Q analysis
The schedule below also needs a beat process:  celery -A studio_api.jobs.celery_app beat
"""

from celery import Celery
from celery.schedules import crontab
from celery.signals import worker_init, worker_process_init

from studio_api.settings import get_settings

QUEUES = ("training", "analysis", "build")

_settings = get_settings()

celery_app = Celery("studio", broker=_settings.redis_url)

celery_app.conf.update(
    # Our own `jobs` table is the source of truth for status/results.
    result_backend=None,
    task_ignore_result=True,
    # Reliability (NFR-3): ack after completion so a killed worker's message
    # requeues. It is usually dropped as a duplicate (jobs/runtime.py).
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
        "studio_api.agent.scheduler",
        "studio_api.datasets",
        "studio_api.training",
        "studio_api.deploy",
        "studio_api.monitor",
        "studio_api.hpo",
        "studio_api.explain",
        "studio_api.projects.scheduler",
        "studio_api.backups.scheduler",
    ),
    # R6.1: nothing scheduled a drift check before this — only the Deploy
    # page's manual button did. Runs on the hour for every deployment
    # currently serving traffic (studio_api.monitor.scheduler).
    # R7.3: nothing ever hard-deleted a project past its 30-day soft-delete
    # grace period before this (studio_api.projects.scheduler). Runs once a
    # day, off-peak, since it's pure cleanup with no urgency.
    # R1.3: fails a `running` job whose heartbeat stopped: its worker died, and
    # any redelivery came while the heartbeat was still fresh. A handler hung
    # inside a live worker keeps its heartbeat fresh and is not caught. Every 10
    # minutes, so a job is caught soon after it crosses the 30-minute threshold.
    # R1.4: nothing backed up the database before this (studio_api.backups).
    # Runs off-peak, after the project-purge job so a backup never races a
    # purge that's still deleting rows (not a hard dependency — pg_dump
    # against a live DB is consistent either way — just avoids the two
    # heaviest scheduled jobs overlapping for no reason).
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
        "recover-stale-plans": {
            "task": "studio.recover_stale_plans",
            "schedule": crontab(),  # every minute
        },
        "db-backup-daily": {
            "task": "studio.daily_db_backup",
            "schedule": crontab(hour=3, minute=30),
        },
    },
)


@worker_init.connect  # type: ignore[untyped-decorator]  # celery has no stubs
def _clean_sandbox_workspaces(**_kwargs: object) -> None:
    """A worker that was killed leaves its workspaces, and the data in them.
    `worker_init` fires once, in the main process, before any task."""
    from studio_api.sandbox_runner import clean_workspaces

    clean_workspaces()


@worker_process_init.connect  # type: ignore[untyped-decorator]  # celery has no stubs
def _init_worker_tracing(**_kwargs: object) -> None:
    """Start OpenTelemetry inside each worker child (R8.2).

    Hooked to `worker_process_init` rather than done at import because Celery
    forks its workers, and the span exporter's background thread does not
    survive a fork: instrumenting the parent would leave every child queueing
    spans that nothing drains. This signal fires inside the child, after the
    fork, which is the only place the exporter thread can actually live.

    Does nothing unless `otel_exporter_endpoint` is set, so an untraced
    deployment is unaffected — and nothing is imported at module scope for it,
    keeping `celery -A ... beat` and the eager test path as cheap as before.
    """
    from studio_api.observability import configure_worker_tracing

    configure_worker_tracing(get_settings())
