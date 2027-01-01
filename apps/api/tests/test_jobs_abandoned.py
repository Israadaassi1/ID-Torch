"""What happens to the row a job was driving when its handler never records an
outcome: reaped, cancelled before it started, or an exception got past it.
Each row is left as a real dead worker leaves it (job running, heartbeat old).
"""

import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from helpers import make_project, make_user
from studio_api.jobs import runtime, service
from studio_api.jobs.runtime import STALE_RUNNING_SECONDS, JobContext
from studio_api.models import (
    ActivityEvent,
    BuildStatus,
    Dataset,
    DatasetVersion,
    Deployment,
    DeploymentBuild,
    DeployStatus,
    Explanation,
    ExplanationStatus,
    HpoStudy,
    Job,
    JobStatus,
    MlModel,
    ModelTask,
    ModelVersion,
    RegistryModel,
    RegistryVersion,
    Run,
    RunStatus,
    StudyStatus,
    VersionAuthor,
    VersionStatus,
)


def _long_ago() -> datetime:
    return datetime.now(UTC) - timedelta(seconds=STALE_RUNNING_SECONDS + 60)


class World:
    """One project's rows, made directly: no handler has to run."""

    def __init__(self, session: AsyncSession, project_id: uuid.UUID) -> None:
        self.session = session
        self.project_id = project_id
        self.published: list[tuple[str, dict[str, Any]]] = []

    async def add(self, row: Any) -> Any:
        self.session.add(row)
        await self.session.commit()
        return row

    async def model_version(self) -> ModelVersion:
        model = await self.add(
            MlModel(project_id=self.project_id, name=uuid.uuid4().hex, task=ModelTask.custom)
        )
        return await self.add(
            ModelVersion(
                ml_model_id=model.id, version=1, code_snapshot_key="k",
                entrypoint="model.py:Model", created_by=VersionAuthor.user,
            )
        )

    async def run(self, status: RunStatus, **values: Any) -> Run:
        version = await self.model_version()
        return await self.add(
            Run(
                project_id=self.project_id, ml_model_id=version.ml_model_id,
                model_version_id=version.id, name="r", status=status, **values,
            )
        )

    async def dataset_version(self, status: VersionStatus) -> DatasetVersion:
        dataset = await self.add(Dataset(project_id=self.project_id, name=uuid.uuid4().hex))
        return await self.add(
            DatasetVersion(dataset_id=dataset.id, version=1, storage_prefix="p", status=status)
        )

    async def study(self, status: StudyStatus) -> HpoStudy:
        data = await self.dataset_version(VersionStatus.ready)
        return await self.add(
            HpoStudy(
                project_id=self.project_id, dataset_version_id=data.id, name="s",
                objective={"direction": "maximize"}, search_space={}, status=status,
            )
        )

    async def registry_version(self) -> RegistryVersion:
        run = await self.run(RunStatus.succeeded)
        registry = await self.add(RegistryModel(project_id=self.project_id, name=uuid.uuid4().hex))
        return await self.add(
            RegistryVersion(
                registry_model_id=registry.id, version=1, run_id=run.id,
                model_version_id=run.model_version_id, checkpoint_key="c",
            )
        )

    async def deployment(
        self, status: DeployStatus, *, serving: bool
    ) -> tuple[Deployment, DeploymentBuild]:
        version = await self.registry_version()
        deployment = await self.add(
            Deployment(
                project_id=self.project_id, registry_version_id=version.id,
                slug=uuid.uuid4().hex, status=status,
                active_build_id=uuid.uuid4() if serving else None,
            )
        )
        build = await self.add(
            DeploymentBuild(
                deployment_id=deployment.id, registry_version_id=version.id,
                status=BuildStatus.testing,
            )
        )
        return deployment, build

    async def explanation(self) -> Explanation:
        version = await self.registry_version()
        return await self.add(
            Explanation(
                registry_version_id=version.id, method="permutation_importance",
                status=ExplanationStatus.running,
            )
        )

    async def job(
        self, kind: str, args: dict[str, Any], status: JobStatus = JobStatus.running,
        *, stale: bool = True, **values: Any,
    ) -> Job:
        job = await self.add(
            Job(
                project_id=self.project_id, kind=kind, queue=kind.split(".")[0],
                args={k: str(v) for k, v in args.items()}, status=status, **values,
            )
        )
        if stale:
            await self.session.execute(
                update(Job).where(Job.id == job.id).values(updated_at=_long_ago())
            )
            await self.session.commit()
        return job

    async def reload(self, row: Any) -> Any:
        await self.session.refresh(row)
        return row

    async def activity(self, event: str) -> list[dict[str, Any]]:
        rows = await self.session.scalars(
            select(ActivityEvent.payload).where(
                ActivityEvent.project_id == self.project_id, ActivityEvent.event == event
            )
        )
        return list(rows)

    def events(self, name: str) -> list[dict[str, Any]]:
        return [data for event, data in self.published if event == name]


@pytest.fixture
async def world(
    client: httpx.AsyncClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[World]:
    from studio_api.events import service as events
    from studio_api.jobs import abandoned

    async with client:
        user = await make_user(client, "abandoned")
        project_id = uuid.UUID(await make_project(client, user))
        built = World(db_session, project_id)
        real = events.publish

        async def record(channel: str, event: str, data: dict[str, Any]) -> None:
            built.published.append((event, data))
            await real(channel, event, data)

        monkeypatch.setattr(events, "publish", record)  # what emit() calls
        monkeypatch.setattr(abandoned, "publish", record)
        yield built


# --- Reaped: the worker died mid-job -----------------------------------------


@pytest.mark.parametrize("status", [RunStatus.queued, RunStatus.starting, RunStatus.running])
async def test_reaping_a_training_job_fails_its_run(world: World, status: RunStatus) -> None:
    run = await world.run(status)
    await world.job("training.run", {"run_id": run.id})

    await service.reap_stale_jobs(world.session)

    await world.reload(run)
    assert run.status == RunStatus.failed
    assert run.finished_at is not None
    assert run.failure is not None and "heartbeat" in run.failure["tail"][0]
    assert world.events("run.status") == [{"run_id": str(run.id), "status": "failed"}]


@pytest.mark.parametrize("status", [RunStatus.paused, RunStatus.succeeded, RunStatus.stopped])
async def test_reaping_leaves_a_settled_run_alone(world: World, status: RunStatus) -> None:
    run = await world.run(status)
    job = await world.job("training.run", {"run_id": run.id})

    assert job.id in await service.reap_stale_jobs(world.session)

    await world.reload(run)
    assert run.status == status and run.failure is None
    assert world.events("run.status") == []


async def test_reaping_an_old_job_leaves_a_run_another_job_has_taken_over(world: World) -> None:
    run = await world.run(RunStatus.running)
    await world.job("training.run", {"run_id": run.id})
    await world.job("training.run", {"run_id": run.id}, JobStatus.queued, stale=False)

    await service.reap_stale_jobs(world.session)

    assert (await world.reload(run)).status == RunStatus.running


@pytest.mark.parametrize("status", [StudyStatus.queued, StudyStatus.running])
async def test_reaping_a_sweep_job_fails_its_study(world: World, status: StudyStatus) -> None:
    study = await world.study(status)
    await world.job("training.hpo_study", {"study_id": study.id})

    await service.reap_stale_jobs(world.session)

    await world.reload(study)
    assert study.status == StudyStatus.failed
    assert study.summary_md is not None and study.summary_md.startswith("Study failed: No heart")
    assert world.events("hpo.failed") == [{"study_id": str(study.id), "best_value": None}]


async def test_reaping_leaves_a_completed_study_alone(world: World) -> None:
    study = await world.study(StudyStatus.completed)
    await world.job("training.hpo_study", {"study_id": study.id})

    await service.reap_stale_jobs(world.session)

    await world.reload(study)
    assert study.status == StudyStatus.completed and study.summary_md is None


@pytest.mark.parametrize(
    ("before", "serving", "after"),
    [
        (DeployStatus.building, False, DeployStatus.failed),
        (DeployStatus.deploying, True, DeployStatus.healthy),
        (DeployStatus.stopped, True, DeployStatus.stopped),
    ],
)
async def test_reaping_a_build_job_fails_the_build(
    world: World, before: DeployStatus, serving: bool, after: DeployStatus
) -> None:
    deployment, build = await world.deployment(before, serving=serving)
    await world.job("build.deployment", {"build_id": build.id})

    await service.reap_stale_jobs(world.session)

    await world.reload(build)
    await world.reload(deployment)
    assert build.status == BuildStatus.failed
    assert build.error is not None and "heartbeat" in build.error
    assert deployment.status == after
    assert world.events("deployment.status_changed") == [
        {"deployment_id": str(deployment.id), "status": "build_failed"}
    ]


async def test_reaping_a_superseded_build_leaves_the_newer_redeploy_in_charge(
    world: World,
) -> None:
    deployment, build = await world.deployment(DeployStatus.deploying, serving=True)
    await world.add(
        DeploymentBuild(
            deployment_id=deployment.id, registry_version_id=deployment.registry_version_id,
            status=BuildStatus.building,
        )
    )
    await world.job("build.deployment", {"build_id": build.id})

    await service.reap_stale_jobs(world.session)

    assert (await world.reload(build)).status == BuildStatus.failed
    assert (await world.reload(deployment)).status == DeployStatus.deploying


async def test_reaping_an_explain_job_fails_the_explanation(world: World) -> None:
    explanation = await world.explanation()
    await world.job("analysis.explain", {"explanation_id": explanation.id})

    await service.reap_stale_jobs(world.session)

    await world.reload(explanation)
    assert explanation.status == ExplanationStatus.failed
    assert explanation.error is not None and "heartbeat" in explanation.error


@pytest.mark.parametrize(
    ("kind", "status", "announced"),
    [
        ("analysis.dataset_ingest", VersionStatus.processing, True),
        ("analysis.dataset_fetch_url", VersionStatus.uploading, False),
        ("analysis.dataset_fetch_torchvision", VersionStatus.uploading, False),
        ("analysis.dataset_fetch_huggingface", VersionStatus.uploading, False),
    ],
)
async def test_reaping_a_dataset_job_fails_the_version(
    world: World, kind: str, status: VersionStatus, announced: bool
) -> None:
    version = await world.dataset_version(status)
    await world.job(kind, {"dataset_version_id": version.id})

    await service.reap_stale_jobs(world.session)

    await world.reload(version)
    assert version.status == VersionStatus.failed
    assert version.error is not None and "heartbeat" in version.error
    expected = [{"dataset_version_id": str(version.id), "status": "failed"}] if announced else []
    assert await world.activity("dataset.version_status") == expected


async def test_reaping_a_fetch_job_leaves_the_version_to_its_queued_ingest(
    world: World,
) -> None:
    version = await world.dataset_version(VersionStatus.uploading)
    args = {"dataset_version_id": version.id}
    await world.job("analysis.dataset_fetch_url", args)
    await world.job("analysis.dataset_ingest", args, JobStatus.queued, stale=False)

    await service.reap_stale_jobs(world.session)

    assert (await world.reload(version)).status == VersionStatus.uploading


@pytest.mark.parametrize(
    "kind", ["analysis.split_leakage", "analysis.dataset_report", "analysis.diagnose_run"]
)
async def test_reaping_a_job_that_owns_no_status_row_touches_none(
    world: World, kind: str
) -> None:
    run = await world.run(RunStatus.running)
    version = await world.dataset_version(VersionStatus.processing)
    job = await world.job(kind, {"run_id": run.id, "dataset_version_id": version.id})

    assert job.id in await service.reap_stale_jobs(world.session)

    assert (await world.reload(run)).status == RunStatus.running
    assert (await world.reload(version)).status == VersionStatus.processing


# --- Cancelled with nobody left to act on it ---------------------------------


async def test_cancelling_a_queued_job_closes_out_its_row(world: World) -> None:
    run = await world.run(RunStatus.queued)
    study = await world.study(StudyStatus.queued)
    deployment, build = await world.deployment(DeployStatus.building, serving=False)
    version = await world.dataset_version(VersionStatus.processing)
    explanation = await world.explanation()
    for kind, args in (
        ("training.run", {"run_id": run.id}),
        ("training.hpo_study", {"study_id": study.id}),
        ("build.deployment", {"build_id": build.id}),
        ("analysis.dataset_ingest", {"dataset_version_id": version.id}),
        ("analysis.explain", {"explanation_id": explanation.id}),
    ):
        job = await world.job(kind, args, JobStatus.queued, stale=False)
        assert (await service.cancel_job(world.session, job)).status == JobStatus.cancelled

    assert (await world.reload(run)).status == RunStatus.stopped
    assert (await world.reload(study)).summary_md == "Sweep cancelled before it started."
    assert (await world.reload(build)).status == BuildStatus.failed
    assert (await world.reload(deployment)).status == DeployStatus.failed
    assert (await world.reload(version)).status == VersionStatus.failed
    assert (await world.reload(explanation)).status == ExplanationStatus.failed


async def test_cancelling_a_running_job_leaves_its_row_to_the_handler(world: World) -> None:
    run = await world.run(RunStatus.running)
    job = await world.job("training.run", {"run_id": run.id}, stale=False)

    await service.cancel_job(world.session, job)

    assert (await world.reload(run)).status == RunStatus.running


async def _old_cancelled_job(world: World, run: Run) -> None:
    await world.job(
        "training.run", {"run_id": run.id}, JobStatus.cancelled,
        finished_at=datetime.now(UTC) - timedelta(hours=1),
    )


async def test_a_cancel_the_dead_worker_never_saw_is_finished_by_the_reaper(
    world: World,
) -> None:
    run = await world.run(RunStatus.running)
    await world.session.execute(update(Run).values(updated_at=_long_ago()).where(Run.id == run.id))
    await world.session.commit()
    await _old_cancelled_job(world, run)

    assert await service.reap_stale_jobs(world.session) == []

    assert (await world.reload(run)).status == RunStatus.stopped


async def test_an_old_cancelled_job_does_not_stop_a_run_that_was_just_resumed(
    world: World,
) -> None:
    run = await world.run(RunStatus.queued)  # resume: the new job isn't there yet
    await _old_cancelled_job(world, run)

    await service.reap_stale_jobs(world.session)

    assert (await world.reload(run)).status == RunStatus.queued


# --- Exceptions and JobCancelled getting past the handler --------------------


@pytest.mark.parametrize(
    ("raised", "status"),
    [(OSError("disk full"), RunStatus.failed), (runtime.JobCancelled(), RunStatus.stopped)],
)
async def test_a_handler_that_leaves_without_recording_an_outcome(
    world: World, monkeypatch: pytest.MonkeyPatch, raised: Exception, status: RunStatus
) -> None:
    async def handler(_ctx: JobContext) -> None:
        raise raised

    monkeypatch.setitem(runtime._registry, "training.run", handler)
    run = await world.run(RunStatus.starting)
    job = await world.job("training.run", {"run_id": run.id}, JobStatus.queued, stale=False)

    await runtime.execute(job.id)

    await world.reload(run)
    assert run.status == status
    if status == RunStatus.failed:
        assert run.failure is not None and run.failure["tail"] == ["OSError: disk full"]


# --- Heartbeat ----------------------------------------------------------------


async def test_heartbeat_ticks_through_blocking_work_and_stops_with_the_handler(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[datetime] = []

    async def handler(ctx: JobContext) -> None:
        async with ctx._sessions() as session:
            await session.execute(
                update(Job).where(Job.id == ctx.job_id).values(updated_at=_long_ago())
            )
            await session.commit()
        time.sleep(1.5)  # noqa: ASYNC251 - blocking on purpose
        async with ctx._sessions() as session:
            beat = await session.scalar(select(Job.updated_at).where(Job.id == ctx.job_id))
            assert beat is not None
            seen.append(beat)

    monkeypatch.setitem(runtime._registry, "analysis.t_ok", handler)
    monkeypatch.setattr(runtime, "HEARTBEAT_SECONDS", 0.1)
    job = await world.job("analysis.t_ok", {}, JobStatus.queued, stale=False)

    await runtime.execute(job.id)

    assert seen[0] > datetime.now(UTC) - timedelta(minutes=1)
    assert (await world.reload(job)).status == JobStatus.succeeded
    finished = job.updated_at
    time.sleep(0.5)  # noqa: ASYNC251 - blocking on purpose
    assert (await world.reload(job)).updated_at == finished


async def test_a_heartbeat_never_touches_a_finished_job(world: World) -> None:
    job = await world.job("analysis.t_ok", {}, JobStatus.failed)
    before = (await world.reload(job)).updated_at

    await runtime._beat(job.id)

    assert (await world.reload(job)).updated_at == before
    assert job.status == JobStatus.failed


# --- Finishing and settling are one transaction -------------------------------


async def _failing_handler(_ctx: JobContext) -> None:
    raise OSError("disk full")


async def test_an_event_that_cannot_be_sent_does_not_strand_the_row(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studio_api.jobs import abandoned

    async def broken(*_args: Any, **_kwargs: Any) -> None:
        raise ConnectionError("activity feed down")

    monkeypatch.setattr(abandoned, "emit", broken)
    monkeypatch.setattr(runtime, "emit", broken, raising=False)
    monkeypatch.setitem(runtime._registry, "training.run", _failing_handler)
    run = await world.run(RunStatus.starting)
    job = await world.job("training.run", {"run_id": run.id}, JobStatus.queued, stale=False)

    await runtime.execute(job.id)

    assert (await world.reload(job)).status == JobStatus.failed
    assert (await world.reload(run)).status == RunStatus.failed
    assert world.events("run.status")  # the second event was still sent


async def test_a_job_is_not_recorded_finished_unless_its_row_is_too(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As if the worker died between the two writes."""
    from studio_api.jobs import abandoned

    async def dies(*_args: Any, **_kwargs: Any) -> None:
        raise ConnectionError("worker gone")

    monkeypatch.setattr(abandoned, "settle", dies)
    monkeypatch.setitem(runtime._registry, "training.run", _failing_handler)
    run = await world.run(RunStatus.starting)
    job = await world.job("training.run", {"run_id": run.id}, JobStatus.queued, stale=False)

    with pytest.raises(ConnectionError):
        await runtime.execute(job.id)

    # Still "running", so the reaper will find both.
    assert (await world.reload(job)).status == JobStatus.running


# --- Queued jobs whose message never arrives ----------------------------------


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Job ids handed to the broker; nothing is run."""
    from studio_api.jobs import tasks

    ids: list[str] = []
    monkeypatch.setattr(
        tasks.execute_job, "apply_async", lambda args, queue: ids.append(args[0])
    )
    return ids


async def _queued(
    world: World, *, age: timedelta, queue: str = "training"
) -> tuple[Job, Run]:
    # A queue of the test's own: other tests leave running jobs in the real ones.
    run = await world.run(RunStatus.queued)
    job = await world.job(
        "training.run", {"run_id": run.id}, JobStatus.queued, stale=False,
        created_at=datetime.now(UTC) - age,
    )
    await world.session.execute(
        update(Job).where(Job.id == job.id)
        .values(queue=queue, updated_at=datetime.now(UTC) - age)
    )
    await world.session.commit()
    return job, run


async def test_a_job_queued_too_long_is_sent_again_once_per_interval(
    world: World, sent: list[str]
) -> None:
    job, run = await _queued(world, age=timedelta(hours=2))
    fresh, _ = await _queued(world, age=timedelta(minutes=1))

    await service.reap_stale_jobs(world.session)
    await service.reap_stale_jobs(world.session)  # the next beat tick

    assert sent.count(str(job.id)) == 1
    assert str(fresh.id) not in sent
    assert (await world.reload(job)).status == JobStatus.queued
    assert (await world.reload(run)).status == RunStatus.queued


async def test_a_job_no_worker_ever_takes_is_failed_with_its_row(
    world: World, sent: list[str]
) -> None:
    job, run = await _queued(world, age=timedelta(days=2), queue=f"dead-{uuid.uuid4().hex[:6]}")

    assert job.id in await service.reap_stale_jobs(world.session)

    assert (await world.reload(job)).status == JobStatus.failed
    assert (await world.reload(run)).status == RunStatus.failed
    assert str(job.id) not in sent


@pytest.mark.parametrize("sign_of_life", ["running", "recently_started"])
async def test_a_long_backlog_behind_working_workers_is_not_failed(
    world: World, sent: list[str], sign_of_life: str
) -> None:
    queue = f"busy-{uuid.uuid4().hex[:6]}"
    other = await world.job(
        "analysis.t_ok", {},
        JobStatus.running if sign_of_life == "running" else JobStatus.succeeded,
        stale=False, started_at=datetime.now(UTC) - timedelta(minutes=5),
    )
    await world.session.execute(update(Job).where(Job.id == other.id).values(queue=queue))
    await world.session.commit()
    job, run = await _queued(world, age=timedelta(days=2), queue=queue)

    await service.reap_stale_jobs(world.session)

    assert (await world.reload(job)).status == JobStatus.queued
    assert (await world.reload(run)).status == RunStatus.queued
    assert str(job.id) in sent


async def test_an_unreachable_broker_fails_the_job_and_says_so(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studio_api.errors import ApiError
    from studio_api.jobs import tasks

    def refuse(**_kwargs: Any) -> None:
        raise ConnectionError("broker down")

    monkeypatch.setattr(tasks.execute_job, "apply_async", refuse)
    run = await world.run(RunStatus.queued)

    with pytest.raises(ApiError) as raised:
        await service.enqueue_job(
            world.session, "training.run", {"run_id": str(run.id)}, project_id=world.project_id
        )

    assert raised.value.status == 503 and raised.value.code == "jobs.unavailable"
    job = await world.session.get(Job, uuid.UUID(raised.value.details["job_id"]))
    assert job is not None and (await world.reload(job)).status == JobStatus.failed
    assert (await world.reload(run)).status == RunStatus.failed
