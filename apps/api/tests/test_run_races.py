"""A training handler and the things that change its run underneath it: pause,
resume and the reaper. The handler is called directly, the trainer mostly
stubbed, so each interleaving is exact rather than hoped for."""

import asyncio
import contextlib
import json
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import func, select, update

from studio_api.errors import ApiError
from studio_api.jobs import service as jobs_service
from studio_api.jobs.runtime import JobCancelled, JobContext
from studio_api.jobs.tasks import execute_job
from studio_api.models import (
    Artifact,
    Job,
    JobStatus,
    MetricSplit,
    Run,
    RunLog,
    RunMetric,
    RunStatus,
    VersionStatus,
)
from studio_api.runs import router as runs_router
from studio_api.storage import service as storage
from studio_api.training import executor
from test_jobs_abandoned import World, world  # noqa: F401 — `world` is a fixture


@pytest.fixture
async def harness(world: World, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Any]:  # noqa: F811
    engine, sessions = executor._sessions()
    statuses: list[str] = []

    async def no_code(_key: str) -> dict[str, str]:
        return {}

    async def record(_channel: str, event: str, data: dict[str, Any]) -> None:
        if event == "run.status":
            statuses.append(data["status"])

    monkeypatch.setattr(executor, "load_snapshot", no_code)
    monkeypatch.setattr(executor, "publish", record)

    async def job(run: Run, status: JobStatus = JobStatus.running) -> JobContext:
        args = {"run_id": str(run.id)}
        row = await world.add(
            Job(project_id=world.project_id, kind="training.run", queue="training",
                args=args, status=status)
        )
        return JobContext(row.id, args, world.project_id, sessions)

    async def set_status(run: Run, status: RunStatus, ctx: JobContext, job: JobStatus) -> None:
        """What pause, resume or the reaper commit, from their own session."""
        async with sessions() as session:
            await session.execute(update(Run).where(Run.id == run.id).values(status=status))
            await session.execute(update(Job).where(Job.id == ctx.job_id).values(status=job))
            await session.commit()

    async def read(run: Run) -> Run:
        async with sessions() as session:
            found = await session.get(Run, run.id)
            assert found is not None
            return found

    yield SimpleNamespace(
        world=world, job=job, set_status=set_status, read=read, statuses=statuses
    )
    await engine.dispose()


def _checkpoint(run: Run, name: str) -> str:
    return f"{run.id}/checkpoints/{name}"


def _save(workspace: Path, name: str, content: str) -> None:
    (workspace / "outputs").mkdir(exist_ok=True)
    (workspace / "outputs" / name).write_text(content)


async def test_a_resumed_job_waits_and_the_paused_one_still_saves_its_checkpoint(
    harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = await harness.world.run(RunStatus.queued)
    first = await harness.job(run)
    plain = SimpleNamespace(id=run.id)  # for the stub, which runs in its own task
    second: list[JobContext] = []
    resumed_from: list[str] = []
    resumed, release = asyncio.Event(), asyncio.Event()

    async def trainer(ctx: JobContext, _s: Any, _r: uuid.UUID, workspace: Path) -> int | str:
        if ctx is first:
            # Paused, then resumed, before this handler has saved anything.
            await harness.set_status(plain, RunStatus.queued, first, JobStatus.cancelled)
            second.append(await harness.job(plain))
            resumed.set()
            await release.wait()
            _save(workspace, "last.pt", "epoch 3")
            return "cancelled"
        resumed_from.append((workspace / "resume.pt").read_text())
        return 0

    monkeypatch.setattr(executor, "_run_and_stream", trainer)

    old = asyncio.create_task(executor.execute_training(first))
    await asyncio.wait_for(resumed.wait(), 60)
    new = asyncio.create_task(executor.execute_training(second[0]))
    await asyncio.sleep(4 * executor.POLL_SECONDS)
    assert not new.done() and (await harness.read(run)).status == RunStatus.queued

    release.set()
    with pytest.raises(JobCancelled):
        await asyncio.wait_for(old, 60)
    await asyncio.wait_for(new, 60)

    assert resumed_from == ["epoch 3"]
    assert (await harness.read(run)).status == RunStatus.succeeded
    assert "stopped" not in harness.statuses


async def test_a_pause_during_starting_is_not_overwritten_by_running(
    harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = await harness.world.run(RunStatus.queued)
    ctx = await harness.job(run)
    real = executor._set_status

    async def pause_after_starting(*args: Any) -> Any:
        moved = await real(*args)
        if args[3] == RunStatus.starting:
            await harness.set_status(run, RunStatus.paused, ctx, JobStatus.cancelled)
        return moved

    monkeypatch.setattr(executor, "_set_status", pause_after_starting)
    monkeypatch.setattr(executor, "TRAIN_TABULAR", "import time\ntime.sleep(60)\n")

    with pytest.raises(JobCancelled):
        await asyncio.wait_for(executor.execute_training(ctx), 60)

    assert (await harness.read(run)).status == RunStatus.paused
    assert harness.statuses == ["starting"]


@pytest.mark.parametrize("exit_code", [0, 1])
async def test_a_reaped_handler_cannot_overwrite_the_failed_run(
    harness: Any, monkeypatch: pytest.MonkeyPatch, exit_code: int
) -> None:
    run = await harness.world.run(RunStatus.queued)
    ctx = await harness.job(run)

    async def trainer(*_: Any) -> int:
        await harness.set_status(run, RunStatus.failed, ctx, JobStatus.failed)
        return exit_code

    monkeypatch.setattr(executor, "_run_and_stream", trainer)

    await executor.execute_training(ctx)

    assert (await harness.read(run)).status == RunStatus.failed
    assert harness.statuses == ["starting"]
    diagnoses = await harness.world.session.scalar(
        select(func.count()).select_from(Job).where(
            Job.kind == "analysis.diagnose_run", Job.args["run_id"].astext == str(run.id)
        )
    )
    assert diagnoses == 0


async def test_a_reaped_handler_stops_its_trainer(
    harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = await harness.world.run(RunStatus.queued)
    ctx = await harness.job(run)
    real = executor._set_status

    async def reap_once_running(*args: Any) -> Any:
        moved = await real(*args)
        if args[3] == RunStatus.running:
            await harness.set_status(run, RunStatus.failed, ctx, JobStatus.failed)
        return moved

    monkeypatch.setattr(executor, "_set_status", reap_once_running)
    monkeypatch.setattr(executor, "TRAIN_TABULAR", "import time\ntime.sleep(60)\n")

    with pytest.raises(JobCancelled):
        await asyncio.wait_for(executor.execute_training(ctx), 30)

    assert (await harness.read(run)).status == RunStatus.failed


@pytest.mark.parametrize(
    ("metric", "values", "best"),
    [
        ("accuracy", [0.5, 0.9, 0.7], {"score": 0.9, "name": "val_accuracy", "value": 0.9}),
        ("mse", [3.0, 1.0, 2.0], {"score": -1.0, "name": "val_mse", "value": 1.0}),
    ],
)
async def test_a_resume_without_saved_progress_is_told_the_best_score(
    harness: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    metric: str,
    values: list[float],
    best: dict[str, Any],
) -> None:
    run = await harness.world.run(RunStatus.queued)  # paused, then resumed
    ctx = await harness.job(run)
    for step, value in enumerate(values, start=1):
        rows = [("train", "loss", 1.0), ("val", metric, value)]
        if metric == "mse":  # the regression trainer emits val loss and val mse
            rows.append(("val", "loss", value))
        for split, name, number in rows:
            await harness.world.add(
                RunMetric(run_id=run.id, split=MetricSplit(split), name=name,
                          step=step, value=number)
            )
    (tmp_path / "last.pt").write_text("epoch 3")
    await storage.upload_file("runs", _checkpoint(run, "last.pt"), str(tmp_path / "last.pt"))
    seen: list[dict[str, Any]] = []

    async def trainer(_c: Any, _s: Any, _r: Any, workspace: Path) -> int:
        seen.append(json.loads((workspace / "config.json").read_text()))
        return 0

    monkeypatch.setattr(executor, "_run_and_stream", trainer)

    await executor.execute_training(ctx)

    assert seen[0]["start_epoch"] == 3
    assert seen[0]["best_metric"] == {**best, "step": 2}


async def test_resume_saves_the_status_and_its_job_together(
    harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A queued run with no job yet is what the old job, winding down, stops."""
    data = await harness.world.dataset_version(VersionStatus.ready)
    run = await harness.world.run(RunStatus.paused, dataset_version_id=data.id)
    visible: list[RunStatus] = []

    async def enqueue(session: Any, kind: str, args: dict[str, Any], **kw: Any) -> Job:
        visible.append((await harness.read(run)).status)
        job = Job(project_id=kw["project_id"], kind=kind, queue="training", args=args)
        session.add(job)
        await session.commit()
        return job

    async def resolve(session: Any, run_id: uuid.UUID, *_: Any) -> Run | None:
        return await session.get(Run, run_id)

    monkeypatch.setattr(jobs_service, "enqueue_job", enqueue)
    monkeypatch.setattr(runs_router, "_resolve_run", resolve)

    await runs_router.resume_run(run.id, SimpleNamespace(id=None), harness.world.session)

    assert visible == [RunStatus.paused]
    assert (await harness.read(run)).status == RunStatus.queued


async def test_pause_does_not_overwrite_a_run_that_just_finished(
    harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = await harness.world.run(RunStatus.running)
    ctx = await harness.job(run)

    async def resolve_then_finish(session: Any, run_id: uuid.UUID, *_: Any) -> Run | None:
        stale = await session.get(Run, run_id)
        await harness.set_status(run, RunStatus.succeeded, ctx, JobStatus.succeeded)
        return stale

    monkeypatch.setattr(runs_router, "_resolve_run", resolve_then_finish)

    with pytest.raises(ApiError):
        await runs_router.pause_run(run.id, SimpleNamespace(id=None), harness.world.session)

    assert (await harness.read(run)).status == RunStatus.succeeded


async def test_stop_does_not_overwrite_a_run_that_just_finished(
    harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = await harness.world.run(RunStatus.queued)
    ctx = await harness.job(run)

    async def resolve_then_finish(session: Any, run_id: uuid.UUID, *_: Any) -> Run | None:
        stale = await session.get(Run, run_id)
        await harness.set_status(run, RunStatus.succeeded, ctx, JobStatus.succeeded)
        return stale

    monkeypatch.setattr(runs_router, "_resolve_run", resolve_then_finish)

    await runs_router.stop_run(run.id, SimpleNamespace(id=None), harness.world.session)

    assert (await harness.read(run)).status == RunStatus.succeeded


async def _stop(harness: Any, run: Run) -> None:
    await runs_router.stop_run(run.id, SimpleNamespace(id=None), harness.world.session)


def _resolve_as_read(monkeypatch: pytest.MonkeyPatch, then: Any = None) -> None:
    async def resolve(session: Any, run_id: uuid.UUID, *_: Any) -> Run | None:
        stale = await session.get(Run, run_id)
        if then is not None:
            await then()
        return stale

    monkeypatch.setattr(runs_router, "_resolve_run", resolve)


async def _job_status(harness: Any, ctx: JobContext) -> JobStatus | None:
    return await harness.world.session.scalar(select(Job.status).where(Job.id == ctx.job_id))


async def test_stopping_a_paused_run_stops_it(
    harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = await harness.world.run(RunStatus.paused)
    _resolve_as_read(monkeypatch)

    await _stop(harness, run)

    stopped = await harness.read(run)
    assert stopped.status == RunStatus.stopped and stopped.finished_at is not None


async def test_stop_wins_over_a_resume_that_lands_under_it(
    harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = await harness.world.run(RunStatus.paused)
    new: list[JobContext] = []

    async def resume() -> None:  # status and job saved, run.job_id not yet
        new.append(await harness.job(run, JobStatus.queued))
        await harness.set_status(run, RunStatus.queued, new[0], JobStatus.queued)

    _resolve_as_read(monkeypatch, resume)

    await _stop(harness, run)

    assert (await harness.read(run)).status == RunStatus.stopped
    assert await _job_status(harness, new[0]) == JobStatus.cancelled


@pytest.mark.parametrize("claimed_as", [RunStatus.queued, RunStatus.starting])
async def test_stop_reaches_a_claimed_job_the_run_does_not_name_yet(
    harness: Any, monkeypatch: pytest.MonkeyPatch, claimed_as: RunStatus
) -> None:
    run = await harness.world.run(claimed_as)
    ctx = await harness.job(run)
    _resolve_as_read(monkeypatch)

    await _stop(harness, run)

    assert await _job_status(harness, ctx) == JobStatus.cancelled
    assert (await harness.read(run)).status == RunStatus.stopped


async def test_a_second_stop_finishes_a_cancellation_the_first_never_made(
    harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The API died between committing "stopped" and cancelling the job."""
    finished = datetime.now(UTC) - timedelta(minutes=5)
    run = await harness.world.run(RunStatus.stopped, finished_at=finished)
    ctx = await harness.job(run)
    _resolve_as_read(monkeypatch)
    published: list[str] = []

    async def record(_channel: str, event: str, _data: dict[str, Any]) -> None:
        published.append(event)

    monkeypatch.setattr(runs_router, "publish", record)

    await _stop(harness, run)
    await _stop(harness, run)  # nothing left to do: still not an error

    assert await _job_status(harness, ctx) == JobStatus.cancelled
    after = await harness.read(run)
    assert after.status == RunStatus.stopped and after.finished_at == finished
    assert published == []


@pytest.mark.parametrize("status", [RunStatus.succeeded, RunStatus.failed])
async def test_a_finished_run_cannot_be_stopped(
    harness: Any, monkeypatch: pytest.MonkeyPatch, status: RunStatus
) -> None:
    run = await harness.world.run(status)
    _resolve_as_read(monkeypatch)

    with pytest.raises(ApiError) as refused:
        await _stop(harness, run)

    assert refused.value.status == 409


async def test_pause_and_resume_tell_open_pages(
    harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = await harness.world.dataset_version(VersionStatus.ready)
    run = await harness.world.run(RunStatus.running, dataset_version_id=data.id)

    async def record(_channel: str, event: str, message: dict[str, Any]) -> None:
        if event == "run.status":
            harness.statuses.append(message["status"])

    async def enqueue(session: Any, kind: str, args: dict[str, Any], **kw: Any) -> Job:
        job = Job(project_id=kw["project_id"], kind=kind, queue="training", args=args)
        session.add(job)
        await session.commit()
        return job

    monkeypatch.setattr(runs_router, "publish", record)
    monkeypatch.setattr(jobs_service, "enqueue_job", enqueue)
    _resolve_as_read(monkeypatch)
    user = SimpleNamespace(id=None)

    await runs_router.pause_run(run.id, user, harness.world.session)
    assert harness.statuses == ["paused"]
    await runs_router.resume_run(run.id, user, harness.world.session)
    assert harness.statuses == ["paused", "queued"]


async def test_a_resume_the_broker_will_not_take_leaves_the_run_resumable(
    harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = await harness.world.dataset_version(VersionStatus.ready)
    run = await harness.world.run(RunStatus.paused, dataset_version_id=data.id)
    _resolve_as_read(monkeypatch)

    def broker_down(**_: Any) -> None:
        raise ConnectionError("broker down")

    monkeypatch.setattr(execute_job, "apply_async", broker_down)
    user = SimpleNamespace(id=None)

    with pytest.raises(ApiError) as refused:
        await runs_router.resume_run(run.id, user, harness.world.session)

    assert refused.value.status == 503
    left = await harness.read(run)
    assert left.status == RunStatus.paused and left.failure is None
    monkeypatch.setattr(execute_job, "apply_async", lambda **_: SimpleNamespace(id="stub"))
    await runs_router.resume_run(run.id, user, harness.world.session)
    assert (await harness.read(run)).status == RunStatus.queued


async def _nothing(*_: Any) -> None:
    pass


def _trainer(monkeypatch: pytest.MonkeyPatch, script: str) -> None:
    monkeypatch.setattr(executor, "TRAIN_TABULAR", script)


async def _logs(harness: Any, run: Run) -> list[str]:
    rows = await harness.world.session.scalars(
        select(RunLog.line).where(RunLog.run_id == run.id).order_by(RunLog.seq)
    )
    return list(rows.all())


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        (  # over readline's limit, then far more than a pipe holds
            "import sys\nsys.stdout.write('x' * 200000 + '\\n')\n"
            "for i in range(200): print('y' * 1000)\n",
            ["x" * 4000, *["y" * 1000] * 200],
        ),
        ("print('a\\x00b')\n", ["a\ufffdb"]),
        (  # a progress bar: its last state only
            "import sys\nfor i in range(3000): sys.stdout.write('\\rstep %d' % i)\n"
            "print()\nprint('done')\n",
            ["step 2999", "done"],
        ),
    ],
    ids=["long-line", "nul", "progress"],
)
async def test_any_output_is_logged_bounded_and_the_run_succeeds(
    harness: Any, monkeypatch: pytest.MonkeyPatch, script: str, expected: list[str]
) -> None:
    run = await harness.world.run(RunStatus.queued)
    ctx = await harness.job(run)
    _trainer(monkeypatch, script)

    await asyncio.wait_for(executor.execute_training(ctx), 90)

    assert (await harness.read(run)).status == RunStatus.succeeded
    assert await _logs(harness, run) == expected


async def test_a_failing_log_write_neither_stops_the_draining_nor_passes_silently(
    harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = await harness.world.run(RunStatus.queued)
    ctx = await harness.job(run)

    async def broken(*_: Any) -> None:
        raise OSError("log table gone")

    monkeypatch.setattr(executor, "_append_log", broken)
    warned: list[str] = []  # not caplog: the app's logging setup drops its handler
    monkeypatch.setattr(
        executor.logger, "warning", lambda message, *args, **_: warned.append(message % args)
    )
    _trainer(monkeypatch, "for i in range(500): print('z' * 1000)\n")

    await asyncio.wait_for(executor.execute_training(ctx), 60)

    assert (await harness.read(run)).status == RunStatus.succeeded
    assert warned[-1].endswith("500 stdout lines were not logged")


async def test_an_error_while_streaming_does_not_leave_the_trainer_running(
    harness: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run = await harness.world.run(RunStatus.queued)
    ctx = await harness.job(run)
    beat = tmp_path / "beat"
    _trainer(
        monkeypatch,
        "import time\nfor i in range(150):\n"
        f"    open({str(beat)!r}, 'a').write('.'); time.sleep(0.1)\n",
    )

    async def broken(*_: Any) -> int:
        while not beat.exists():  # noqa: ASYNC110 — a subprocess writes it
            await asyncio.sleep(0.1)
        raise OSError("database gone")

    monkeypatch.setattr(executor, "_ingest_metrics", broken)

    with pytest.raises(OSError):
        await asyncio.wait_for(executor.execute_training(ctx), 60)

    size = beat.stat().st_size
    await asyncio.sleep(1)
    assert beat.stat().st_size == size


def _metric_line(step: int, value: float) -> str:
    return json.dumps({"step": step, "split": "train", "name": "loss", "value": value}) + "\n"


async def _metric_values(harness: Any, run: Run) -> list[tuple[int, float]]:
    rows = await harness.world.session.execute(
        select(RunMetric.step, RunMetric.value)
        .where(RunMetric.run_id == run.id)
        .order_by(RunMetric.step)
    )
    return [(row.step, row.value) for row in rows]


async def test_metrics_reported_again_overwrite(harness: Any, tmp_path: Path) -> None:
    run = await harness.world.run(RunStatus.running)
    ctx = await harness.job(run)
    _, sessions = executor._sessions()
    (tmp_path / "metrics.jsonl").write_text(_metric_line(1, 2.0))
    await executor._ingest_metrics(sessions, ctx, run.id, tmp_path, 0)
    (tmp_path / "metrics.jsonl").write_text(_metric_line(1, 1.0) + _metric_line(1, 0.5))

    await executor._ingest_metrics(sessions, ctx, run.id, tmp_path, 0)

    assert await _metric_values(harness, run) == [(1, 0.5)]


async def test_a_half_written_metrics_line_is_not_lost(harness: Any, tmp_path: Path) -> None:
    run = await harness.world.run(RunStatus.running)
    ctx = await harness.job(run)
    _, sessions = executor._sessions()
    line = _metric_line(1, 1.0)
    (tmp_path / "metrics.jsonl").write_text(line[:20])
    offset = await executor._ingest_metrics(sessions, ctx, run.id, tmp_path, 0)
    (tmp_path / "metrics.jsonl").write_text(line)

    await executor._ingest_metrics(sessions, ctx, run.id, tmp_path, offset)

    assert await _metric_values(harness, run) == [(1, 1.0)]


def _outputs(tmp_path: Path, *names: str) -> None:
    (tmp_path / "outputs").mkdir(exist_ok=True)
    for name in names:
        (tmp_path / "outputs" / name).write_bytes(b"x" * 1000)


async def test_checkpoints_are_uploaded_so_that_any_crash_leaves_a_resumable_run(
    harness: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run = await harness.world.run(RunStatus.running)
    ctx = await harness.job(run)
    _outputs(tmp_path, "best.pt", "last.pt", "optimizer.pt", "vocab.json")
    uploaded: list[str] = []

    async def record(_bucket: str, key: str, _path: str) -> None:
        uploaded.append(key.rsplit("/", 1)[1])

    monkeypatch.setattr(storage, "upload_file", record)
    _, sessions = executor._sessions()

    await executor._collect_outputs(sessions, ctx, run.id, tmp_path)

    # optimizer.pt rewrites best.pt on resume; last.pt says "resumable".
    assert uploaded == ["vocab.json", "optimizer.pt", "best.pt", "last.pt"]


async def test_a_later_pause_does_not_count_the_same_object_again(
    harness: Any, tmp_path: Path
) -> None:
    run = await harness.world.run(RunStatus.running)
    ctx = await harness.job(run)
    _outputs(tmp_path, "best.pt", "last.pt", "optimizer.pt")
    _, sessions = executor._sessions()

    for _ in range(3):
        await executor._collect_outputs(sessions, ctx, run.id, tmp_path)

    total = await harness.world.session.scalar(
        select(func.sum(Artifact.size_bytes)).where(Artifact.run_id == run.id)
    )
    assert total == 3000


async def test_a_resume_that_lands_during_a_pause_is_not_cancelled(
    harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = await harness.world.run(RunStatus.running)
    old = await harness.job(run)
    new: list[JobContext] = []

    async def then_resumed(_run: Run, _status: RunStatus) -> None:
        new.append(await harness.job(run, JobStatus.queued))
        await harness.set_status(run, RunStatus.queued, new[0], JobStatus.queued)

    monkeypatch.setattr(runs_router, "_publish_status", then_resumed)
    _resolve_as_read(monkeypatch)

    await runs_router.pause_run(run.id, SimpleNamespace(id=None), harness.world.session)

    assert await _job_status(harness, old) == JobStatus.cancelled
    assert await _job_status(harness, new[0]) == JobStatus.queued
    assert (await harness.read(run)).status == RunStatus.queued


async def test_stop_wins_over_a_pause_that_lands_under_it(
    harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = await harness.world.run(RunStatus.running)
    await harness.job(run)
    _resolve_as_read(monkeypatch)
    real = jobs_service.cancel_job
    _, sessions = executor._sessions()
    refused: list[ApiError] = []

    async def pause_first(session: Any, job: Job) -> Job:
        """A pause arriving after stop's own update, before the job is cancelled."""
        monkeypatch.setattr(jobs_service, "cancel_job", real)
        async with sessions() as other:
            try:
                await runs_router.pause_run(run.id, SimpleNamespace(id=None), other)
            except ApiError as exc:
                refused.append(exc)
        return await real(session, await session.get(Job, job.id, populate_existing=True))

    monkeypatch.setattr(jobs_service, "cancel_job", pause_first)

    with contextlib.suppress(ApiError):  # the pause may have cancelled the job first
        await _stop(harness, run)

    assert (await harness.read(run)).status == RunStatus.stopped
    assert [error.status for error in refused] == [409]


async def test_a_pause_and_resume_cannot_slip_inside_another_pause(
    harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = await harness.world.dataset_version(VersionStatus.ready)
    run = await harness.world.run(RunStatus.running, dataset_version_id=data.id)
    await harness.job(run)
    # Plain id from here on: pause_run refreshes `run` while the other task works.
    run_id = run.id
    _resolve_as_read(monkeypatch)
    monkeypatch.setattr(execute_job, "apply_async", lambda **_: SimpleNamespace(id="stub"))
    real = runs_router._live_jobs
    _, sessions = executor._sessions()
    user = SimpleNamespace(id=None)
    others: list[asyncio.Task[None]] = []

    async def pause_resume_claim() -> None:
        async with sessions() as session:
            with contextlib.suppress(ApiError):  # refused once the first pause is in
                await runs_router.pause_run(run_id, user, session)
        async with sessions() as session:
            await runs_router.resume_run(run_id, user, session)
        async with sessions() as session:  # a worker claims the resumed job
            await session.execute(update(Run).where(Run.id == run_id).values(status="running"))
            await session.execute(
                update(Job)
                .where(Job.args["run_id"].astext == str(run_id), Job.status == JobStatus.queued)
                .values(status=JobStatus.running)
            )
            await session.commit()

    async def interrupted(session: Any, of: uuid.UUID) -> list[uuid.UUID]:
        monkeypatch.setattr(runs_router, "_live_jobs", real)
        ids = await real(session, of)
        others.append(asyncio.create_task(pause_resume_claim()))
        await asyncio.wait(others, timeout=3)  # it may be waiting on our row lock
        return ids

    monkeypatch.setattr(runs_router, "_live_jobs", interrupted)

    await runs_router.pause_run(run_id, user, harness.world.session)
    await asyncio.wait_for(others[0], 30)

    running = await harness.world.session.scalar(
        select(func.count()).select_from(Job).where(
            Job.args["run_id"].astext == str(run_id), Job.status == JobStatus.running
        )
    )
    status = (await harness.read(SimpleNamespace(id=run_id))).status
    assert (status, running) != (RunStatus.paused, 1)


async def test_a_child_holding_the_pipe_does_not_hold_up_the_run(
    harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = await harness.world.run(RunStatus.queued)
    ctx = await harness.job(run)
    monkeypatch.setattr(executor, "DRAIN_IDLE_SECONDS", 2.0, raising=False)
    warned: list[str] = []
    monkeypatch.setattr(
        executor.logger, "warning", lambda message, *args, **_: warned.append(message % args)
    )
    _trainer(
        monkeypatch,
        "import subprocess, sys\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(40)'], cwd='/')\n"
        "print('spawned')\n",
    )

    await asyncio.wait_for(executor.execute_training(ctx), 30)

    assert (await harness.read(run)).status == RunStatus.succeeded
    assert await _logs(harness, run) == ["spawned"]
    assert any("still open" in message for message in warned)


def _slow_writes(monkeypatch: pytest.MonkeyPatch, *delays: float) -> None:
    """Each write waits the next delay, then the last one for ever after."""
    real = executor._append_log
    waits = list(delays)

    async def slow(*args: Any) -> None:
        await asyncio.sleep(waits.pop(0) if len(waits) > 1 else waits[0])
        await real(*args)

    monkeypatch.setattr(executor, "_append_log", slow)


async def test_a_backlog_printed_just_before_exit_is_all_stored(
    harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = await harness.world.run(RunStatus.queued)
    ctx = await harness.job(run)
    _slow_writes(monkeypatch, 0.1)  # one line per write would take over 500 s
    _trainer(monkeypatch, "for i in range(5000): print(i)\n")

    await asyncio.wait_for(executor.execute_training(ctx), 60)

    assert await _logs(harness, run) == [str(i) for i in range(5000)]


async def test_an_error_after_a_large_backlog_is_kept(
    harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = await harness.world.run(RunStatus.queued)
    ctx = await harness.job(run)
    monkeypatch.setattr(executor, "DRAIN_MAX_SECONDS", 5.0, raising=False)
    _slow_writes(monkeypatch, 0.1)
    # All on stderr: the error is behind the backlog in the same pipe.
    _trainer(
        monkeypatch,
        "import sys\nfor i in range(5000): print(i, file=sys.stderr)\n"
        "raise ValueError('the real error')\n",
    )

    await asyncio.wait_for(executor.execute_training(ctx), 60)

    failed = await harness.read(run)
    assert failed.status == RunStatus.failed
    assert failed.failure["tail"][-1] == "ValueError: the real error"
    assert (await _logs(harness, run))[-1] == "ValueError: the real error"


async def test_one_slow_write_loses_nothing(
    harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = await harness.world.run(RunStatus.queued)
    ctx = await harness.job(run)
    monkeypatch.setattr(executor, "DRAIN_IDLE_SECONDS", 1.0, raising=False)
    monkeypatch.setattr(executor, "LOG_BACKLOG_LINES", 10, raising=False)
    _slow_writes(monkeypatch, 3.0, 0.0)  # longer than the idle limit, backlog full
    _trainer(monkeypatch, "for i in range(100): print(i)\n")

    await asyncio.wait_for(executor.execute_training(ctx), 60)

    assert await _logs(harness, run) == [str(i) for i in range(100)]


async def test_a_hung_write_leaves_no_task_behind_an_error(
    harness: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run = await harness.world.run(RunStatus.queued)
    ctx = await harness.job(run)
    monkeypatch.setattr(executor, "LOG_BACKLOG_LINES", 10, raising=False)
    printed = tmp_path / "printed"

    async def hung(*_: Any) -> None:
        await asyncio.sleep(3600)

    async def broken(*args: Any) -> int:
        if not printed.exists():
            return 0
        await asyncio.sleep(1)  # the backlog fills behind the hung write
        raise OSError("database gone")

    monkeypatch.setattr(executor, "_append_log", hung)
    monkeypatch.setattr(executor, "_ingest_metrics", broken)
    _trainer(
        monkeypatch,
        "import time\nfor i in range(100): print(i, flush=True)\n"
        f"open({str(printed)!r}, 'w').close(); time.sleep(60)\n",
    )

    with pytest.raises(OSError, match="database gone"):
        await asyncio.wait_for(executor.execute_training(ctx), 45)

    assert len(asyncio.all_tasks()) == 1


async def test_a_line_is_published_while_the_trainer_is_still_running(
    harness: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run = await harness.world.run(RunStatus.queued)
    ctx = await harness.job(run)
    assert ctx.project_id is not None
    ended = tmp_path / "ended"
    seen: list[tuple[bool, dict[str, Any]]] = []
    real = executor.publish

    async def publish(channel: str, event: str, data: dict[str, Any]) -> None:
        if event == "run.log":
            seen.append((ended.exists(), data))
        await real(channel, event, data)

    monkeypatch.setattr(executor, "publish", publish)
    _trainer(
        monkeypatch,
        "import time\nprint('early', flush=True); time.sleep(5)\n"
        f"open({str(ended)!r}, 'w').close()\n",
    )

    await asyncio.wait_for(executor.execute_training(ctx), 60)

    assert seen == [
        (False, {"run_id": str(run.id), "seq": 1, "stream": "stdout", "line": "early"})
    ]


async def test_a_failing_reader_stops_the_other_one_and_the_trainer(
    harness: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run = await harness.world.run(RunStatus.queued)
    ctx = await harness.job(run)
    beat = tmp_path / "beat"
    real = executor._log_lines
    calls = 0

    async def lines(stream: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            while not beat.exists():  # noqa: ASYNC110 — a subprocess writes it
                await asyncio.sleep(0.1)
            raise OSError("pipe broke")
        async for line in real(stream):
            yield line

    monkeypatch.setattr(executor, "_log_lines", lines)
    _trainer(
        monkeypatch,
        "import time\nfor i in range(300):\n"
        f"    open({str(beat)!r}, 'a').write('.'); time.sleep(0.1)\n",
    )

    with pytest.raises(OSError, match="pipe broke"):
        await asyncio.wait_for(executor.execute_training(ctx), 25)

    size = beat.stat().st_size
    await asyncio.sleep(0.5)
    assert beat.stat().st_size == size
    assert len(asyncio.all_tasks()) == 1
