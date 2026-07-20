"""Celery application (docs/02-architecture.md §2.4).

Queues are fleets: `training` (GPU), `analysis` (CPU), `build` (docker/exports).
A worker binds to one queue:  celery -A studio_api.jobs.celery_app worker -Q analysis
"""

from celery import Celery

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
        "studio_api.datasets",
        "studio_api.training",
        "studio_api.deploy",
        "studio_api.monitor",
        "studio_api.hpo",
        "studio_api.explain",
    ),
)
