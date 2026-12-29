"""Scheduled drift checks (R6.1). Pure config assertions — actually running
the beat-triggered task needs a DB (it queries Deployment and calls
enqueue_job), covered by test_drift.py's existing DB-backed drift tests for
the check itself; this file only proves the schedule wires up correctly."""

from celery.schedules import crontab

from studio_api.jobs.celery_app import celery_app
from studio_api.models import DeployStatus
from studio_api.monitor.scheduler import _MONITORED_STATUSES


def test_schedule_drift_checks_task_is_registered() -> None:
    assert "studio.schedule_drift_checks" in celery_app.tasks


def test_beat_fires_the_drift_scheduler_hourly() -> None:
    entry = celery_app.conf.beat_schedule["drift-checks-hourly"]
    assert entry["task"] == "studio.schedule_drift_checks"
    assert entry["schedule"] == crontab(minute=0)


def test_monitored_statuses_are_exactly_the_traffic_serving_ones() -> None:
    # building/deploying: no live traffic yet. stopped/failed: none any more.
    assert set(_MONITORED_STATUSES) == {
        DeployStatus.healthy, DeployStatus.deploying, DeployStatus.degraded,
    }
