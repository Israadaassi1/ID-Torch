"""Job system tests.

Celery runs in eager mode (STUDIO_CELERY_EAGER=true in conftest): tasks
execute inline in a worker thread against the real test database, so the
full enqueue → execute → status pipeline is exercised without a broker.
"""

import uuid
from datetime import UTC, datetime, timedelta

import httpx
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from helpers import add_member, make_project, make_user
from studio_api.jobs import runtime, service
from studio_api.jobs.runtime import STALE_RUNNING_SECONDS, is_stale_running
from studio_api.jobs.service import reap_stale_jobs
from studio_api.models import Job, JobStatus

# Test job handlers (analysis.t_ok / t_fail / t_cancels) are registered in
# conftest so every test module can use them regardless of collection order.


# --- R1.3: staleness check (pure, no DB) -------------------------------------


class TestIsStaleRunning:
    def test_a_row_with_no_heartbeat_is_never_stale(self) -> None:
        assert is_stale_running(None, datetime.now(UTC)) is False

    def test_a_fresh_heartbeat_is_not_stale(self) -> None:
        now = datetime.now(UTC)
        assert is_stale_running(now - timedelta(seconds=5), now) is False

    def test_just_under_the_threshold_is_not_stale(self) -> None:
        now = datetime.now(UTC)
        updated = now - timedelta(seconds=STALE_RUNNING_SECONDS - 1)
        assert is_stale_running(updated, now) is False

    def test_past_the_threshold_is_stale(self) -> None:
        now = datetime.now(UTC)
        updated = now - timedelta(seconds=STALE_RUNNING_SECONDS + 1)
        assert is_stale_running(updated, now) is True


async def test_enqueue_runs_to_success(client: httpx.AsyncClient, db_session: AsyncSession) -> None:
    async with client:
        user = await make_user(client, "runner")
        job = await service.enqueue_job(
            db_session, "analysis.t_ok", {"x": 1}, created_by=uuid.UUID(user["id"])
        )
        r = await client.get(f"/api/v1/jobs/{job.id}", headers=user["headers"])
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "succeeded"
    assert body["progress"] == 1.0
    assert body["args"] == {"x": 1}
    assert body["queue"] == "analysis"
    assert body["started_at"] is not None and body["finished_at"] is not None


async def test_failure_records_error(client: httpx.AsyncClient, db_session: AsyncSession) -> None:
    async with client:
        user = await make_user(client, "runner")
        job = await service.enqueue_job(
            db_session, "analysis.t_fail", {}, created_by=uuid.UUID(user["id"])
        )
        r = await client.get(f"/api/v1/jobs/{job.id}", headers=user["headers"])
    body = r.json()
    assert body["status"] == "failed"
    assert "ValueError: boom" in body["error"]


async def test_unknown_kind_rejected(db_session: AsyncSession) -> None:
    try:
        await service.enqueue_job(db_session, "analysis.nope", {})
        raise AssertionError("expected ApiError")
    except Exception as exc:
        assert getattr(exc, "code", "") == "validation.failed"


async def test_cancel_queued_job_and_duplicate_delivery(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user = await make_user(client, "runner")
        # Craft a queued row directly (not dispatched) to simulate a job
        # waiting in a busy queue.
        job = Job(kind="analysis.t_ok", queue="analysis", created_by=uuid.UUID(user["id"]))
        db_session.add(job)
        await db_session.commit()

        r = await client.post(f"/api/v1/jobs/{job.id}/cancel", headers=user["headers"])
        assert r.status_code == 200
        assert r.json()["status"] == "cancelled"

        # Worker picks it up afterwards (at-least-once delivery): must be a no-op.
        await runtime.execute(job.id)
        await db_session.refresh(job)
        assert job.status == JobStatus.cancelled

        # Cancelling a finished job is a conflict.
        r = await client.post(f"/api/v1/jobs/{job.id}/cancel", headers=user["headers"])
        assert r.status_code == 409


async def test_a_stale_running_job_is_resumed_by_a_redelivery(db_session: AsyncSession) -> None:
    """R1.3: simulates the worker that had this job dying without acking —
    celery_app.py's task_reject_on_worker_lost then redelivers the same
    job_id to another worker, which must resume it rather than skip it as a
    duplicate of a (no longer existing) live attempt."""
    job = Job(kind="analysis.t_ok", queue="analysis", status=JobStatus.running)
    db_session.add(job)
    await db_session.commit()
    stale = datetime.now(UTC) - timedelta(seconds=STALE_RUNNING_SECONDS + 60)
    await db_session.execute(update(Job).where(Job.id == job.id).values(updated_at=stale))
    await db_session.commit()

    await runtime.execute(job.id)
    await db_session.refresh(job)
    assert job.status == JobStatus.succeeded
    assert job.progress == 1.0


async def test_a_fresh_running_job_is_left_alone_by_a_redelivery(
    db_session: AsyncSession,
) -> None:
    """The counterpart: a job that's genuinely still running elsewhere (its
    heartbeat is recent) must not be double-executed just because some
    redelivery — a real duplicate, not a resumption — also arrived."""
    job = Job(kind="analysis.t_ok", queue="analysis", status=JobStatus.running)
    db_session.add(job)
    await db_session.commit()

    await runtime.execute(job.id)
    await db_session.refresh(job)
    # Not resumed: still sitting exactly as the (simulated) live attempt left it.
    assert job.status == JobStatus.running
    assert job.progress == 0.0


async def test_reaper_fails_a_stale_running_job_with_no_live_redelivery(
    db_session: AsyncSession,
) -> None:
    """R1.3: the gap the redelivery-based resume (above) can't cover — a
    worker that hung instead of crashing is never redelivered by the broker,
    so nothing ever revisits the row unless something proactively scans for
    it. The reaper marks it failed rather than resuming it: a second
    execute_job for the same job_id could race a worker that isn't actually
    dead, just slow to report a heartbeat again."""
    job = Job(kind="analysis.t_ok", queue="analysis", status=JobStatus.running)
    db_session.add(job)
    await db_session.commit()
    stale = datetime.now(UTC) - timedelta(seconds=STALE_RUNNING_SECONDS + 60)
    await db_session.execute(update(Job).where(Job.id == job.id).values(updated_at=stale))
    await db_session.commit()

    reaped = await reap_stale_jobs(db_session)
    assert reaped == [job.id]
    await db_session.refresh(job)
    assert job.status == JobStatus.failed
    assert "heartbeat" in (job.error or "")


async def test_reaper_leaves_a_fresh_running_job_alone(db_session: AsyncSession) -> None:
    job = Job(kind="analysis.t_ok", queue="analysis", status=JobStatus.running)
    db_session.add(job)
    await db_session.commit()

    reaped = await reap_stale_jobs(db_session)
    assert reaped == []
    await db_session.refresh(job)
    assert job.status == JobStatus.running


async def test_reaper_ignores_jobs_already_finished(db_session: AsyncSession) -> None:
    job = Job(
        kind="analysis.t_ok", queue="analysis", status=JobStatus.succeeded, progress=1.0
    )
    db_session.add(job)
    await db_session.commit()
    stale = datetime.now(UTC) - timedelta(seconds=STALE_RUNNING_SECONDS + 60)
    await db_session.execute(update(Job).where(Job.id == job.id).values(updated_at=stale))
    await db_session.commit()

    reaped = await reap_stale_jobs(db_session)
    assert reaped == []
    await db_session.refresh(job)
    assert job.status == JobStatus.succeeded


async def test_handler_observing_cancellation(db_session: AsyncSession) -> None:
    job = Job(kind="analysis.t_cancels", queue="analysis")
    db_session.add(job)
    await db_session.commit()

    await runtime.execute(job.id)
    await db_session.refresh(job)
    assert job.status == JobStatus.cancelled
    assert job.error is None


async def test_job_access_rules(client: httpx.AsyncClient, db_session: AsyncSession) -> None:
    async with client:
        owner = await make_user(client, "owner")
        viewer = await make_user(client, "viewer")
        outsider = await make_user(client, "outsider")
        pid = await make_project(client, owner)
        await add_member(client, pid, owner, viewer, "viewer")

        job = await service.enqueue_job(
            db_session,
            "analysis.t_ok",
            {},
            project_id=uuid.UUID(pid),
            created_by=uuid.UUID(owner["id"]),
        )

        # Viewer (member) can read.
        r = await client.get(f"/api/v1/jobs/{job.id}", headers=viewer["headers"])
        assert r.status_code == 200

        # Viewer cannot cancel (editor+): 403, and the job is already finished
        # — authorization must be checked before state.
        r = await client.post(f"/api/v1/jobs/{job.id}/cancel", headers=viewer["headers"])
        assert r.status_code == 403
        assert r.json()["error"]["code"] == "rbac.forbidden"

        # Outsider: 404 — existence never leaks.
        r = await client.get(f"/api/v1/jobs/{job.id}", headers=outsider["headers"])
        assert r.status_code == 404
