"""Scheduled project purge (R7.3). Pure config assertions — actually running
the beat-triggered task needs a DB (it queries and deletes Project rows),
covered by test_projects.py's DB-backed purge_deleted_projects test; this
file only proves the schedule wires up correctly."""

from celery.schedules import crontab

from studio_api.jobs.celery_app import celery_app

# Importing the module (not just studio_api.projects.service, which it
# depends on) is what actually runs its @celery_app.task decorator — same
# reason test_drift_scheduler.py imports from .scheduler specifically.
from studio_api.projects.scheduler import purge_deleted_projects_task  # noqa: F401
from studio_api.projects.service import PURGE_AFTER_DAYS


def test_purge_task_is_registered() -> None:
    assert "studio.purge_deleted_projects" in celery_app.tasks


def test_beat_fires_the_purge_daily() -> None:
    entry = celery_app.conf.beat_schedule["project-purge-daily"]
    assert entry["task"] == "studio.purge_deleted_projects"
    assert entry["schedule"] == crontab(hour=3, minute=0)


def test_grace_period_is_thirty_days() -> None:
    assert PURGE_AFTER_DAYS == 30
