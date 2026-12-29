"""Rollback against redeploys and cutovers, abandoned builds, the model cache
and the TorchServe handler's input checks."""

import asyncio
import threading
import time
import types
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from sqlalchemy import select, update

from studio_api.deploy import build as deploy_build
from studio_api.deploy import bundle, inference
from studio_api.deploy import service as deploy_service
from studio_api.jobs import service as jobs_service
from studio_api.jobs.runtime import JobCancelled
from studio_api.jobs.tasks import execute_job
from studio_api.models import (
    BuildStatus,
    Deployment,
    DeploymentBuild,
    DeployStatus,
    JobStatus,
    RegistryVersion,
)
from studio_api.settings import get_settings
from test_jobs_abandoned import World, world  # noqa: F401
from test_serving import no_model_servers  # noqa: F401 (a fixture)


async def _setup(world: World, status: DeployStatus) -> tuple[Any, Any, dict[str, Any]]:  # noqa: F811
    """An endpoint with an older and a current build, and a newer one in flight."""
    deployment, newest = await world.deployment(status, serving=True)
    ids = {"older": uuid.uuid4(), "current": deployment.active_build_id, "new": newest.id}
    for name, age in (("older", 2), ("current", 1)):
        await world.add(
            DeploymentBuild(
                id=ids[name],
                deployment_id=deployment.id,
                registry_version_id=deployment.registry_version_id,
                status=BuildStatus.ready,
                torchscript_key="t",
                created_at=datetime.now(UTC) - timedelta(days=age),
            )
        )
    await world.session.execute(
        update(Deployment)
        .where(Deployment.id == deployment.id)
        .values(previous_build_id=ids["older"])
    )
    await world.session.commit()
    await world.session.refresh(deployment)
    return deployment, newest, ids


async def _activate(
    world: World, deployment: Deployment, build: DeploymentBuild,  # noqa: F811
    status: JobStatus = JobStatus.running,
) -> None:
    job = await world.job("build.deployment", {"build_id": build.id}, status, stale=False)
    context: Any = SimpleNamespace(job_id=job.id)
    await deploy_build._ready_and_activate(
        deploy_build._sessions()[1],
        context,
        build.id,
        deployment.id,
        world.project_id,
        "t", None, "b", "m", {}, {},
    )


async def _rollback(world: World, deployment: Deployment) -> None:  # noqa: F811
    await deploy_service.rollback(world.session, deployment, None)  # type: ignore[arg-type]


async def test_a_rollback_that_read_before_a_cutover_keeps_the_new_build(world: World) -> None:  # noqa: F811
    deployment, newest, ids = await _setup(world, DeployStatus.deploying)
    async with deploy_build._sessions()[1]() as other:  # the cutover, elsewhere
        row = await other.get(Deployment, deployment.id)
        assert row is not None
        row.previous_build_id, row.active_build_id = row.active_build_id, newest.id
        row.status = DeployStatus.healthy
        await other.commit()
    await _rollback(world, deployment)  # still holds the pre-cutover values
    await world.reload(deployment)
    assert (deployment.active_build_id, deployment.previous_build_id) == (
        ids["current"], ids["new"],
    )


async def test_a_rollback_supersedes_the_build_in_flight(world: World) -> None:  # noqa: F811
    deployment, newest, ids = await _setup(world, DeployStatus.deploying)
    await _rollback(world, deployment)
    await deploy_build._set_build(deploy_build._sessions()[1], newest.id, BuildStatus.testing)
    await world.reload(newest)
    assert newest.status == BuildStatus.failed  # the handler can't revive it
    await _activate(world, deployment, newest)
    await world.reload(deployment)
    await world.reload(newest)
    assert deployment.active_build_id == ids["older"]
    assert deployment.status == DeployStatus.healthy
    assert newest.status == BuildStatus.failed
    assert newest.error is not None and newest.error.startswith("Superseded")


@pytest.mark.parametrize("status", [DeployStatus.stopped, DeployStatus.building])
async def test_a_rollback_leaves_a_stopped_endpoint_stopped(
    world: World, status: DeployStatus  # noqa: F811
) -> None:
    deployment, _, ids = await _setup(world, status)  # building: a stopped redeploy
    await _rollback(world, deployment)
    await world.reload(deployment)
    assert deployment.active_build_id == ids["older"]
    assert deployment.status == DeployStatus.stopped


async def test_a_redeploy_that_read_before_a_stop_does_not_serve(
    world: World, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    monkeypatch.setattr(execute_job, "apply_async", lambda **_: SimpleNamespace(id="stub"))
    deployment, _, _ = await _setup(world, DeployStatus.healthy)
    async with deploy_build._sessions()[1]() as other:
        await other.execute(
            update(Deployment)
            .where(Deployment.id == deployment.id)
            .values(status=DeployStatus.stopped)
        )
        await other.commit()
    version = await world.session.get(RegistryVersion, deployment.registry_version_id)
    assert version is not None
    await deploy_service.redeploy(world.session, deployment, version, None)  # type: ignore[arg-type]
    await world.reload(deployment)
    assert deployment.status == DeployStatus.building


async def test_a_build_whose_job_was_reaped_does_not_activate(world: World) -> None:  # noqa: F811
    deployment, newest, ids = await _setup(world, DeployStatus.deploying)
    with pytest.raises(JobCancelled):
        await _activate(world, deployment, newest, JobStatus.failed)
    active = await world.session.scalar(
        select(Deployment.active_build_id).where(Deployment.id == deployment.id)
    )
    assert active == ids["current"]


@pytest.mark.parametrize("closer", ["failed", "reaped"])
async def test_closing_out_a_build_does_not_deadlock_with_a_rollback(
    world: World, closer: str  # noqa: F811
) -> None:
    """A rollback takes the deployment, then its builds; so must everyone else."""
    deployment, newest, _ = await _setup(world, DeployStatus.deploying)
    job = await world.job("build.deployment", {"build_id": newest.id})  # stale
    sessions = deploy_build._sessions()[1]

    async def close_out() -> None:
        if closer == "failed":
            context: Any = SimpleNamespace(job_id=job.id)
            await deploy_build._fail_build(sessions, context, newest.id, "boom")
        else:
            async with sessions() as session:
                await jobs_service.reap_stale_jobs(session)

    async with sessions() as rollback:  # its two locks, with the other run between
        await rollback.get(Deployment, deployment.id, with_for_update=True)
        task = asyncio.create_task(close_out())
        await asyncio.sleep(1)
        await rollback.execute(
            update(DeploymentBuild)
            .where(DeploymentBuild.id == newest.id)
            .values(status=BuildStatus.testing)
        )
        await rollback.commit()
    await asyncio.wait_for(task, 10)
    await world.reload(newest)
    assert newest.status == BuildStatus.failed


class _FakeServer:
    """What the cache needs of a model server, without a process."""

    alive = True
    retired = False
    users = 0
    idle_timer: asyncio.TimerHandle | None = None
    cached_at = 0.0

    def __init__(self, load: Any) -> None:
        self.lock = asyncio.Lock()
        self.closed = False
        self._load = load

    def start(self, key: str, _deadline: float) -> None:
        self._load(key)

    def close(self) -> None:
        self.closed = True


def _fresh_cache(monkeypatch: pytest.MonkeyPatch, load: Any) -> None:
    """`load(key)` in place of starting a sandbox process."""
    monkeypatch.setattr(inference, "_Server", lambda: _FakeServer(load))


def _load_module(build_id: uuid.UUID, key: str) -> Any:
    return inference._load_module(build_id, key, time.monotonic() + 30)


async def test_the_model_cache_drops_the_least_recently_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loads: list[str] = []
    servers: list[Any] = []

    _fresh_cache(monkeypatch, loads.append)
    monkeypatch.setattr(get_settings(), "serving_max_models", 2)
    a, b, c = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    for build_id, key in ((a, "a"), (b, "b"), (a, "a"), (c, "c"), (a, "a"), (b, "b")):
        server = await _load_module(build_id, key)
        if server not in servers:
            servers.append(server)
    assert loads == ["a", "b", "c", "b"]  # b was the one dropped, a was in use
    assert len(inference._cache) == 2
    assert [server.closed for server in servers] == [False, True, True, False]


class _Context:
    def __init__(self, directory: Path) -> None:
        self.system_properties = {"model_dir": str(directory)}
        self.statuses: dict[int, int] = {}

    def set_response_status(self, code: int = 200, phrase: str = "", idx: int = 0) -> None:
        self.statuses[idx] = code


def _handler(tmp_path: Path, module: torch.nn.Module, example: Any, dtype: str,
             shape: list[int]) -> tuple[Any, _Context]:
    torch.jit.trace(module, example).save(str(tmp_path / "model.ts"))  # type: ignore[no-untyped-call]
    namespace = types.ModuleType("handler")
    exec(bundle.HANDLER_PY.format(dtype=dtype, input_shape=shape), namespace.__dict__)
    context = _Context(tmp_path)

    def call(*payloads: Any) -> Any:
        return namespace.handle([{"body": {"inputs": p}} for p in payloads], context)

    return call, context


@pytest.mark.parametrize("bad", [[1.0], [[1.0, 2.0], [1.0]], [float("nan"), 1.0], "x"])
def test_the_torchserve_handler_answers_422_to_bad_inputs(tmp_path: Path, bad: Any) -> None:
    call, context = _handler(tmp_path, torch.nn.Linear(2, 1), torch.zeros(1, 2), "float32", [2])
    good, rejected = call([1.0, 2.0], bad)  # one bad request doesn't spoil the batch
    assert "output" in good
    assert rejected["error"]["code"] == "validation.failed"
    assert context.statuses == {1: 422}


def test_the_torchserve_handler_rejects_token_ids_outside_the_vocabulary(
    tmp_path: Path,
) -> None:
    module = torch.nn.Embedding(5, 2)
    call, context = _handler(tmp_path, module, torch.zeros(1, 3, dtype=torch.long), "long", [3])
    good, rejected = call([0, 1, 4], [0, 1, 5])
    assert "output" in good
    assert rejected["error"]["code"] == "validation.failed"
    assert context.statuses == {1: 422}


async def test_a_failing_build_keeps_the_superseded_message(world: World) -> None:  # noqa: F811
    deployment, newest, _ = await _setup(world, DeployStatus.deploying)
    sessions = deploy_build._sessions()[1]
    context: Any = SimpleNamespace(job_id=uuid.uuid4())
    async with sessions() as rollback:  # commits while the failing build waits
        await rollback.get(Deployment, deployment.id, with_for_update=True)
        task = asyncio.create_task(
            deploy_build._fail_build(sessions, context, newest.id, "export broke")
        )
        await asyncio.sleep(1)
        await rollback.execute(
            update(DeploymentBuild)
            .where(DeploymentBuild.id == newest.id)
            .values(status=BuildStatus.failed, error="Superseded: rolled back.")
        )
        await rollback.commit()
    await asyncio.wait_for(task, 10)
    await world.reload(newest)
    assert newest.error == "Superseded: rolled back."
    await world.reload(deployment)
    assert deployment.status == DeployStatus.healthy  # still released


async def test_a_rerun_on_an_activated_build_keeps_the_rollback_target(world: World) -> None:  # noqa: F811
    deployment, newest, ids = await _setup(world, DeployStatus.deploying)
    await _activate(world, deployment, newest)
    sessions = deploy_build._sessions()[1]
    context: Any = SimpleNamespace(job_id=uuid.uuid4())
    await deploy_build._set_build(sessions, newest.id, BuildStatus.testing)
    await world.reload(newest)
    assert newest.status == BuildStatus.ready
    await _activate(world, deployment, newest)
    await world.reload(deployment)
    assert (deployment.active_build_id, deployment.previous_build_id) == (
        ids["new"], ids["current"],
    )
    await deploy_build._build(context, sessions, newest.id)  # returns at once


async def test_the_torchserve_handler_reports_non_finite_output(tmp_path: Path) -> None:
    module = torch.nn.Linear(2, 1)
    torch.nn.init.constant_(module.weight, float("inf"))
    call, context = _handler(tmp_path, module, torch.zeros(1, 2), "float32", [2])
    (result,) = call([1.0, 1.0])
    assert result == {
        "error": {
            "code": "model.non_finite_output",
            "message": "The model produced NaN or infinity for this input.",
        }
    }
    assert context.statuses == {0: 500}


@pytest.mark.parametrize("body", [b"not json", b"\xff\xfe\x00", "{"])
def test_a_body_that_is_not_json_fails_only_its_own_request(tmp_path: Path, body: Any) -> None:
    torch.jit.trace(torch.nn.Linear(2, 1), torch.zeros(1, 2)).save(  # type: ignore[no-untyped-call]
        str(tmp_path / "model.ts")
    )
    namespace = types.ModuleType("handler")
    exec(bundle.HANDLER_PY.format(dtype="float32", input_shape=[2]), namespace.__dict__)
    context = _Context(tmp_path)
    bad, good = namespace.handle([{"body": body}, {"body": {"inputs": [1.0, 2.0]}}], context)
    assert bad["error"]["code"] == "validation.failed"
    assert "output" in good
    assert context.statuses == {0: 422}


async def test_concurrent_first_requests_load_a_model_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loads: list[str] = []

    def load(key: str) -> None:
        loads.append(key)
        time.sleep(0.3)
        if len(loads) == 1:
            raise OSError("storage down")

    _fresh_cache(monkeypatch, load)
    build_id = uuid.uuid4()

    async def ten() -> list[Any]:
        requests = [_load_module(build_id, "k") for _ in range(10)]
        return await asyncio.gather(*requests, return_exceptions=True)

    assert all(isinstance(r, OSError) for r in await ten())
    assert len(loads) == 1
    results = await ten()  # the failure was not cached
    assert len(loads) == 2
    assert len(set(map(id, results))) == 1 and not isinstance(results[0], OSError)


async def test_loading_one_model_does_not_hold_up_another(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()

    def load(key: str) -> None:
        if key == "slow":
            release.wait(5)

    _fresh_cache(monkeypatch, load)
    slow = asyncio.create_task(_load_module(uuid.uuid4(), "slow"))
    await asyncio.sleep(0.1)
    await asyncio.wait_for(_load_module(uuid.uuid4(), "fast"), 2)
    assert not slow.done()
    release.set()
    await slow
