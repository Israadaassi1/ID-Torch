"""Job system tests.

Celery runs in eager mode (STUDIO_CELERY_EAGER=true in conftest): tasks
execute inline in a worker thread against the real test database, so the
full enqueue → execute → status pipeline is exercised without a broker.
"""

import uuid

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from helpers import add_member, make_project, make_user
from studio_api.jobs import runtime, service
from studio_api.jobs.runtime import JobCancelled, JobContext, job_handler
from studio_api.models import Job, JobStatus


@job_handler("analysis.t_ok")
async def _ok_handler(ctx: JobContext) -> None:
    await ctx.report_progress(0.5)


@job_handler("analysis.t_fail")
async def _fail_handler(ctx: JobContext) -> None:
    raise ValueError("boom")


@job_handler("analysis.t_cancels")
async def _cancelling_handler(ctx: JobContext) -> None:
    raise JobCancelled()


async def test_enqueue_runs_to_success(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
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


async def test_failure_records_error(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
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
