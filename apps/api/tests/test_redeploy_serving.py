"""A redeploy must not take the endpoint down (FR-13.5): the old build serves
until the new one is activated, and still does if the new one never is."""

import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from helpers import make_project, make_user
from studio_api.deploy import build as build_job
from studio_api.jobs.runtime import JobContext
from studio_api.jobs.tasks import execute_job
from studio_api.models import (
    BuildStatus,
    Deployment,
    DeploymentBuild,
    DeployStatus,
    Job,
    MlModel,
    ModelVersion,
    RegistryModel,
    RegistryVersion,
)
from studio_api.monitor import scheduler


@pytest.fixture(autouse=True)
def _builds_stay_queued(monkeypatch: pytest.MonkeyPatch) -> None:
    """Celery is eager in tests; here the new build must still be in flight."""
    monkeypatch.setattr(execute_job, "apply_async", lambda **_: SimpleNamespace(id="stub"))


async def _add(session: AsyncSession, row: Any) -> Any:
    session.add(row)
    await session.commit()
    return row


async def _serving_deployment(
    client: httpx.AsyncClient, session: AsyncSession, status: DeployStatus
) -> tuple[dict[str, Any], Deployment, RegistryVersion]:
    """A deployment with an active build, and a second version to redeploy."""
    user = await make_user(client, "redeployer")
    project_id = uuid.UUID(await make_project(client, user))
    model = await _add(session, MlModel(project_id=project_id, name="m"))
    mv = await _add(
        session, ModelVersion(ml_model_id=model.id, version=1, code_snapshot_key="x/y.json")
    )
    entry = await _add(session, RegistryModel(project_id=project_id, name="m"))
    old, new = [
        await _add(
            session,
            RegistryVersion(
                registry_model_id=entry.id, version=n, model_version_id=mv.id, checkpoint_key="c"
            ),
        )
        for n in (1, 2)
    ]
    deployment = await _add(
        session,
        Deployment(
            project_id=project_id,
            registry_version_id=old.id,
            slug=f"d-{uuid.uuid4().hex[:10]}",
            status=status,
        ),
    )
    build = await _add(
        session,
        DeploymentBuild(
            deployment_id=deployment.id,
            registry_version_id=old.id,
            status=BuildStatus.ready,
            torchscript_key="old.ts",
            signature={"input_shape": [2]},
        ),
    )
    deployment.active_build_id = build.id
    await _add(session, deployment)
    return user, deployment, new


async def _redeploy(
    client: httpx.AsyncClient,
    user: dict[str, Any],
    deployment: Deployment,
    version: RegistryVersion,
) -> str:
    r = await client.post(
        f"/api/v1/deployments/{deployment.id}/redeploy",
        json={"registry_version_id": str(version.id)},
        headers=user["headers"],
    )
    assert r.status_code == 200, r.text
    return str(r.json()["status"])


async def _serving(client: httpx.AsyncClient, deployment: Deployment) -> int:
    r = await client.get(f"/api/v1/endpoints/{deployment.slug}/metadata")
    if r.status_code == 200:
        assert r.json()["signature"] == {"input_shape": [2]}  # the old build's
    return r.status_code


async def _cancel(session: AsyncSession, client: httpx.AsyncClient, *args: Any) -> None:
    user, deployment = args
    job = await session.scalar(
        select(Job).where(
            Job.project_id == deployment.project_id, Job.kind == "build.deployment"
        )
    )
    assert job is not None
    r = await client.post(f"/api/v1/jobs/{job.id}/cancel", headers=user["headers"])
    assert r.status_code == 200, r.text


async def test_the_old_build_serves_while_the_new_one_builds(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user, deployment, new = await _serving_deployment(
            client, db_session, DeployStatus.healthy
        )
        assert await _serving(client, deployment) == 200
        assert await _redeploy(client, user, deployment, new) == "deploying"
        assert await _serving(client, deployment) == 200


@pytest.mark.parametrize("ending", ["cancelled", "failed"])
async def test_the_old_build_serves_after_the_new_one_does_not_activate(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    ending: str,
) -> None:
    if ending == "failed":
        # Let the job run: the new version has no checkpoint to build from.
        monkeypatch.undo()
    async with client:
        user, deployment, new = await _serving_deployment(
            client, db_session, DeployStatus.healthy
        )
        await _redeploy(client, user, deployment, new)
        if ending == "cancelled":
            await _cancel(db_session, client, user, deployment)
        await db_session.refresh(deployment)
        build = await db_session.scalar(
            select(DeploymentBuild).where(
                DeploymentBuild.deployment_id == deployment.id,
                DeploymentBuild.id != deployment.active_build_id,
            )
        )
        assert build is not None and build.status == BuildStatus.failed
        assert deployment.status == DeployStatus.healthy
        assert deployment.registry_version_id != new.id  # still the one serving
        assert await _serving(client, deployment) == 200


async def test_redeploying_a_stopped_endpoint_does_not_serve_the_old_build(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user, deployment, new = await _serving_deployment(
            client, db_session, DeployStatus.stopped
        )
        assert await _redeploy(client, user, deployment, new) == "building"
        assert await _serving(client, deployment) == 503


async def _build_jobs(session: AsyncSession, deployment: Deployment) -> list[Job]:
    """Oldest first."""
    rows = await session.scalars(
        select(Job)
        .where(Job.project_id == deployment.project_id, Job.kind == "build.deployment")
        .order_by(Job.created_at)
    )
    return list(rows.all())


async def _finish_build(
    session: AsyncSession, deployment: Deployment, job: Job | None = None
) -> None:
    """What the build job does once the new artifacts exist."""
    job = job or (await _build_jobs(session, deployment))[0]
    engine, sessions = build_job._sessions()
    try:
        await build_job._ready_and_activate(
            sessions,
            JobContext(job.id, dict(job.args), deployment.project_id, sessions),
            uuid.UUID(job.args["build_id"]),
            deployment.id,
            deployment.project_id,
            "new.ts", None, "bundle.zip", "model.mar", {"input_shape": [3]}, {},
        )
    finally:
        await engine.dispose()
    await session.refresh(deployment)


@pytest.mark.parametrize("before", [DeployStatus.healthy, DeployStatus.stopped])
async def test_the_new_version_is_named_once_it_is_activated(
    client: httpx.AsyncClient, db_session: AsyncSession, before: DeployStatus
) -> None:
    async with client:
        user, deployment, new = await _serving_deployment(client, db_session, before)
        old_version = deployment.registry_version_id
        await _redeploy(client, user, deployment, new)
        await db_session.refresh(deployment)
        assert deployment.registry_version_id == old_version
        await _finish_build(db_session, deployment)
        assert deployment.registry_version_id == new.id
        assert deployment.status == DeployStatus.healthy  # redeploy starts a stopped one
        r = await client.get(f"/api/v1/endpoints/{deployment.slug}/metadata")
        assert r.json()["signature"] == {"input_shape": [3]}


async def test_a_clock_that_stepped_back_does_not_supersede_the_new_build(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user, deployment, new = await _serving_deployment(
            client, db_session, DeployStatus.healthy
        )
        # As seen from a database clock that has since gone back a few seconds.
        await db_session.execute(
            update(DeploymentBuild)
            .where(DeploymentBuild.id == deployment.active_build_id)
            .values(created_at=datetime.now(UTC) + timedelta(seconds=30))
        )
        await db_session.commit()
        await _redeploy(client, user, deployment, new)
        await _finish_build(db_session, deployment)
        assert deployment.registry_version_id == new.id
        r = await client.get(f"/api/v1/endpoints/{deployment.slug}/metadata")
        assert r.json()["signature"] == {"input_shape": [3]}  # the new build's


async def test_a_stop_during_a_build_stays_stopped(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user, deployment, new = await _serving_deployment(
            client, db_session, DeployStatus.healthy
        )
        await _redeploy(client, user, deployment, new)
        r = await client.post(
            f"/api/v1/deployments/{deployment.id}/stop", headers=user["headers"]
        )
        assert r.status_code == 200, r.text
        await _finish_build(db_session, deployment)
        assert deployment.status == DeployStatus.stopped
        assert deployment.registry_version_id == new.id
        assert await _serving(client, deployment) == 503


@pytest.mark.parametrize("ending", ["cancelled", "failed"])
async def test_a_stopped_endpoint_stays_stopped_when_its_redeploy_does_not_activate(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    ending: str,
) -> None:
    if ending == "failed":
        monkeypatch.undo()
    async with client:
        user, deployment, new = await _serving_deployment(
            client, db_session, DeployStatus.stopped
        )
        await _redeploy(client, user, deployment, new)
        if ending == "cancelled":
            await _cancel(db_session, client, user, deployment)
        await db_session.refresh(deployment)
        assert deployment.status == DeployStatus.stopped
        assert await _serving(client, deployment) == 503


async def test_an_older_build_finishing_last_does_not_replace_the_newer_one(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user, deployment, new = await _serving_deployment(
            client, db_session, DeployStatus.healthy
        )
        old_version = await db_session.get(RegistryVersion, deployment.registry_version_id)
        assert old_version is not None
        await _redeploy(client, user, deployment, old_version)
        await _redeploy(client, user, deployment, new)
        older, newer = await _build_jobs(db_session, deployment)

        await _finish_build(db_session, deployment, newer)
        await _finish_build(db_session, deployment, older)

        assert str(deployment.active_build_id) == newer.args["build_id"]
        assert deployment.registry_version_id == new.id
        assert deployment.status == DeployStatus.healthy
        late = await db_session.get(DeploymentBuild, uuid.UUID(older.args["build_id"]))
        assert late is not None
        await db_session.refresh(late)
        assert late.status == BuildStatus.failed and "Superseded" in (late.error or "")


async def test_an_endpoint_serving_while_it_redeploys_is_still_monitored(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user, deployment, new = await _serving_deployment(
            client, db_session, DeployStatus.healthy
        )
        await _redeploy(client, user, deployment, new)
        await scheduler._schedule_drift_checks()
        jobs = await db_session.scalars(
            select(Job.kind).where(Job.args["deployment_id"].astext == str(deployment.id))
        )
        assert sorted(jobs.all()) == ["analysis.drift_check", "analysis.serving_alert_check"]
