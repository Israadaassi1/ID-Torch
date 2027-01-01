"""Cancelling a job while its handler runs: it stops promptly, leaves nothing
half made, and its row ends up as jobs/abandoned.py leaves a cancelled one."""

import asyncio
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api import sandbox_runner
from studio_api.datasets import fetch, ingest
from studio_api.explain import worker
from studio_api.jobs import runtime, service
from studio_api.jobs.runtime import JobContext
from studio_api.models import (
    Dataset,
    DatasetVersion,
    Explanation,
    ExplanationStatus,
    Job,
    JobStatus,
    Modality,
    RegistryVersion,
    VersionStatus,
)
from studio_api.storage import service as storage
from test_jobs_abandoned import World, world  # noqa: F401 — `world` is a fixture

CSV = b"f1,label\n0,a\n1,b\n3,a\n4,b\n"


@pytest.fixture(autouse=True)
def quick_polls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime, "CANCEL_POLL_SECONDS", 0.05)


def _canceller(world: World, job: Job) -> Callable[[], None]:  # noqa: F811
    """For a thread doing the job's work: cancel the job, then wait long enough
    for the handler to have noticed."""
    loop = asyncio.get_running_loop()

    def cancel() -> None:
        asyncio.run_coroutine_threadsafe(service.cancel_job(world.session, job), loop).result(30)
        time.sleep(1)

    return cancel


async def _queued(world: World, kind: str, **args: Any) -> Job:  # noqa: F811
    return await world.job(kind, args, JobStatus.queued, stale=False)


async def _assert_cancelled(world: World, job: Job, row: Any) -> None:  # noqa: F811
    assert (await world.reload(job)).status == JobStatus.cancelled
    await world.reload(row)
    assert row.status.value == "failed"
    assert row.error == "Cancelled."


async def _kinds(world: World) -> list[str]:  # noqa: F811
    return list(
        await world.session.scalars(select(Job.kind).where(Job.project_id == world.project_id))
    )


async def _uploaded_csv(world: World, tmp_path: Path) -> tuple[DatasetVersion, str]:  # noqa: F811
    version = await world.dataset_version(VersionStatus.processing)
    key = f"{version.id}/data.csv"
    (tmp_path / "data.csv").write_bytes(CSV)
    await storage.upload_file("datasets", key, str(tmp_path / "data.csv"))
    return version, key


async def test_cancelling_ingest_aborts_the_download(
    world: World, monkeypatch: pytest.MonkeyPatch, tmp_path: Path  # noqa: F811
) -> None:
    version, key = await _uploaded_csv(world, tmp_path)
    job = await _queued(
        world, "analysis.dataset_ingest", dataset_version_id=version.id, object_key=key
    )
    cancel = _canceller(world, job)
    client = storage.s3()
    real = client.download_file
    aborted: list[bool] = []
    analyzed: list[Path] = []

    def download_file(bucket: str, key: str, dest: str, Callback: Any) -> None:  # noqa: N803
        def on_chunk(sent: int) -> None:
            cancel()
            Callback(sent)

        try:
            real(bucket, key, dest, Callback=on_chunk)
        except BaseException:
            aborted.append(True)
            raise

    monkeypatch.setattr(client, "download_file", download_file)
    monkeypatch.setattr(ingest, "analyze_file", analyzed.append)

    await runtime.execute(job.id)

    assert aborted and not analyzed
    await _assert_cancelled(world, job, version)


async def test_cancelling_ingest_between_charts_removes_them(
    world: World, monkeypatch: pytest.MonkeyPatch, tmp_path: Path  # noqa: F811
) -> None:
    version, key = await _uploaded_csv(world, tmp_path)
    job = await _queued(
        world, "analysis.dataset_ingest", dataset_version_id=version.id, object_key=key
    )
    charts = [{"key": name, "type": "bar", "title": name} for name in ("one", "two")]
    monkeypatch.setattr(ingest, "profile_file", lambda *_: ({}, [], charts))
    real = storage.put_json
    written: list[str] = []

    async def put_then_cancel(bucket: Any, key: str, payload: object) -> None:
        await real(bucket, key, payload)
        written.append(key)
        await service.cancel_job(world.session, job)

    monkeypatch.setattr(storage, "put_json", put_then_cancel)

    await runtime.execute(job.id)

    assert written == [f"{version.id}/one.json"]
    assert await storage.list_keys("viz", f"{version.id}/") == []
    await _assert_cancelled(world, job, version)


async def test_cancelling_a_url_fetch_during_the_upload_queues_no_ingest(
    world: World, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    version = await world.dataset_version(VersionStatus.uploading)
    job = await _queued(
        world, "analysis.dataset_fetch_url", dataset_version_id=version.id, source_ref="http://x/d"
    )

    async def download(_url: str, directory: Path, _cancelled: Any) -> Path:
        (directory / "data.csv").write_bytes(CSV)
        return directory / "data.csv"

    monkeypatch.setattr(fetch, "_download", download)
    cancel = _canceller(world, job)
    client = storage.s3()
    real = client.upload_file
    uploaded: list[str] = []

    def upload_file(path: str, bucket: str, key: str, Callback: Any) -> None:  # noqa: N803
        uploaded.append(key)
        real(path, bucket, key)  # it lands, and only then is the cancel seen
        cancel()

    monkeypatch.setattr(client, "upload_file", upload_file)

    await runtime.execute(job.id)

    assert len(uploaded) == 1
    assert await storage.stat_object("datasets", uploaded[0]) is None
    assert "analysis.dataset_ingest" not in await _kinds(world)
    await _assert_cancelled(world, job, version)


async def test_cancelling_a_url_fetch_aborts_the_upload(
    world: World, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    version = await world.dataset_version(VersionStatus.uploading)
    job = await _queued(
        world, "analysis.dataset_fetch_url", dataset_version_id=version.id, source_ref="http://x/d"
    )

    async def download(_url: str, directory: Path, _cancelled: Any) -> Path:
        (directory / "data.csv").write_bytes(CSV)
        return directory / "data.csv"

    monkeypatch.setattr(fetch, "_download", download)
    cancel = _canceller(world, job)
    client = storage.s3()
    real = client.upload_file
    uploaded: list[str] = []
    aborted: list[bool] = []

    def upload_file(path: str, bucket: str, key: str, Callback: Any) -> None:  # noqa: N803
        cancelled = False

        def on_chunk(sent: int) -> None:
            nonlocal cancelled
            if not cancelled:
                cancelled = True
                cancel()
            Callback(sent)

        uploaded.append(key)
        try:
            real(path, bucket, key, Callback=on_chunk)
        except BaseException:
            aborted.append(True)
            raise

    monkeypatch.setattr(client, "upload_file", upload_file)

    await runtime.execute(job.id)

    assert aborted
    assert await storage.stat_object("datasets", uploaded[0]) is None
    assert "analysis.dataset_ingest" not in await _kinds(world)
    await _assert_cancelled(world, job, version)


async def test_cancelling_a_torchvision_fetch_stops_between_samples(
    world: World, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    version = await world.dataset_version(VersionStatus.uploading)
    job = await _queued(
        world, "analysis.dataset_fetch_torchvision",
        dataset_version_id=version.id, source_ref="MNIST",
    )
    cancel = _canceller(world, job)
    taken: list[int] = []

    class Samples:
        classes = ["a"]

        def __init__(self, **_: Any) -> None:
            pass

        def __iter__(self) -> Any:
            for index in range(100):
                taken.append(index)
                if index == 1:
                    cancel()
                yield Image.new("L", (4, 4)), 0

    monkeypatch.setattr(fetch, "_resolve_torchvision_class", lambda _: Samples)

    await runtime.execute(job.id)

    assert taken == [0, 1]
    await _assert_cancelled(world, job, version)


async def _explanation(
    world: World, monkeypatch: pytest.MonkeyPatch, tmp_path: Path  # noqa: F811
) -> tuple[Explanation, Job]:
    """A queued tabular explanation whose files are in storage."""
    explanation = await world.explanation()
    dataset = await world.add(
        Dataset(project_id=world.project_id, name=uuid.uuid4().hex, modality=Modality.tabular)
    )
    data = await world.add(
        DatasetVersion(
            dataset_id=dataset.id, version=1, storage_prefix="p", status=VersionStatus.ready
        )
    )
    registered = await world.session.get(RegistryVersion, explanation.registry_version_id)
    assert registered is not None
    registered.dataset_version_id = data.id
    await world.add(registered)
    (tmp_path / "data.csv").write_bytes(CSV)
    await storage.upload_file("runs", "c", str(tmp_path / "data.csv"))
    await storage.upload_file("datasets", "p/data.csv", str(tmp_path / "data.csv"))

    async def snapshot(_key: str) -> dict[str, str]:
        return {}

    async def keys(_bucket: str, _prefix: str) -> list[str]:
        return ["p/data.csv"]

    monkeypatch.setattr(worker, "load_snapshot", snapshot)
    monkeypatch.setattr(storage, "list_keys", keys)
    return explanation, await _queued(world, "analysis.explain", explanation_id=explanation.id)


async def test_cancelling_an_explanation_kills_its_sandboxed_process(
    world: World, monkeypatch: pytest.MonkeyPatch, tmp_path: Path  # noqa: F811
) -> None:
    explanation, job = await _explanation(world, monkeypatch, tmp_path)
    monkeypatch.setattr(worker, "EXPLAIN_SCRIPT", "import time\ntime.sleep(120)\n")
    started = threading.Event()
    real = sandbox_runner.run
    stopped: list[bool] = []

    def run(launch: Any, **kwargs: Any) -> Any:
        started.set()
        try:
            return real(launch, **kwargs)
        except sandbox_runner.Cancelled:
            stopped.append(True)
            raise

    monkeypatch.setattr(sandbox_runner, "run", run)
    handler = asyncio.create_task(runtime.execute(job.id))
    assert await asyncio.to_thread(started.wait, 30)

    began = time.monotonic()
    await service.cancel_job(world.session, job)
    await asyncio.wait_for(handler, 60)

    assert stopped and time.monotonic() - began < 30
    assert (await world.reload(job)).status == JobStatus.cancelled
    await world.reload(explanation)
    assert explanation.status == ExplanationStatus.failed
    assert explanation.error == "Cancelled."


async def test_cancelling_an_explanation_aborts_its_download(
    world: World, monkeypatch: pytest.MonkeyPatch, tmp_path: Path  # noqa: F811
) -> None:
    explanation, job = await _explanation(world, monkeypatch, tmp_path)
    cancel = _canceller(world, job)
    client = storage.s3()
    real = client.download_file
    aborted: list[bool] = []

    def download_file(bucket: str, key: str, dest: str, Callback: Any) -> None:  # noqa: N803
        def on_chunk(sent: int) -> None:
            cancel()
            Callback(sent)

        try:
            real(bucket, key, dest, Callback=on_chunk)
        except BaseException:
            aborted.append(True)
            raise

    monkeypatch.setattr(client, "download_file", download_file)

    await runtime.execute(job.id)

    assert aborted == [True]  # and the next file was never asked for
    await _assert_cancelled(world, job, explanation)


# --- A redelivered job, after an earlier delivery finished -------------------


async def _stored(
    world: World, tmp_path: Path, status: VersionStatus, name: str = "data.csv"  # noqa: F811
) -> tuple[DatasetVersion, str]:
    """A version as `_finish_fetch` leaves it: the file uploaded and recorded."""
    version = await world.dataset_version(status)
    version.storage_prefix = f"{world.project_id}/{version.dataset_id}/v1"  # as fetch does
    version.size_bytes = len(CSV)
    await world.add(version)
    key = f"{version.storage_prefix}/{name}"
    (tmp_path / "data.csv").write_bytes(CSV)
    await storage.upload_file("datasets", key, str(tmp_path / "data.csv"))
    return version, key


def _cancel_on_any_write(
    world: World, job: Job, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Cancel as soon as the second delivery fetches, uploads or writes charts."""
    real_put = storage.put_json
    client = storage.s3()
    real_upload = client.upload_file
    cancel = _canceller(world, job)

    def upload_file(path: str, bucket: str, key: str, Callback: Any) -> None:  # noqa: N803
        real_upload(path, bucket, key)
        cancel()

    async def download(_url: str, directory: Path, _cancelled: Any) -> Path:
        await service.cancel_job(world.session, job)
        (directory / "data.csv").write_bytes(CSV)
        return directory / "data.csv"

    async def put_json(bucket: Any, key: str, payload: object) -> None:
        await real_put(bucket, key, payload)
        await service.cancel_job(world.session, job)

    class Samples:
        def __init__(self, **_: Any) -> None:
            pass

        def __iter__(self) -> Any:
            yield Image.new("L", (4, 4)), 0

    monkeypatch.setattr(fetch, "_download", download)
    monkeypatch.setattr(fetch, "_resolve_torchvision_class", lambda _: Samples)
    monkeypatch.setattr(storage, "put_json", put_json)
    monkeypatch.setattr(client, "upload_file", upload_file)


@pytest.mark.parametrize(
    ("kind", "name"),
    [
        ("analysis.dataset_fetch_url", "data.csv"),
        ("analysis.dataset_fetch_torchvision", "data.zip"),
        ("analysis.dataset_fetch_huggingface", "data.zip"),
    ],
)
async def test_a_redelivered_fetch_leaves_a_finished_version_alone(
    world: World, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,  # noqa: F811
    kind: str, name: str,
) -> None:
    version, key = await _stored(world, tmp_path, VersionStatus.ready, name)
    job = await _queued(world, kind, dataset_version_id=version.id, source_ref="MNIST")
    _cancel_on_any_write(world, job, monkeypatch)

    await runtime.execute(job.id)

    assert await storage.stat_object("datasets", key) is not None
    assert (await world.reload(version)).status == VersionStatus.ready
    assert "analysis.dataset_ingest" not in await _kinds(world)


async def test_a_redelivered_ingest_leaves_a_finished_version_alone(
    world: World, monkeypatch: pytest.MonkeyPatch, tmp_path: Path  # noqa: F811
) -> None:
    version, key = await _stored(world, tmp_path, VersionStatus.ready)
    chart = f"{version.id}/one.json"
    await storage.put_json("viz", chart, {})
    job = await _queued(
        world, "analysis.dataset_ingest", dataset_version_id=version.id, object_key=key
    )
    charts = [{"key": "one", "type": "bar", "title": "one"}]
    monkeypatch.setattr(ingest, "profile_file", lambda *_: ({}, [], charts))
    monkeypatch.setattr(ingest.llm_client, "is_configured", lambda: True)
    queued: list[str] = []

    async def enqueue(_session: Any, kind: str, *_: Any, **__: Any) -> None:
        queued.append(kind)

    monkeypatch.setattr(ingest, "enqueue_job", enqueue)
    _cancel_on_any_write(world, job, monkeypatch)

    await runtime.execute(job.id)

    assert await storage.stat_object("viz", chart) is not None
    assert (await world.reload(version)).status == VersionStatus.ready
    assert queued == ["analysis.dataset_report"]  # the first delivery had not got to it


async def test_a_redelivery_queues_the_ingest_the_first_one_never_did_once(
    world: World, tmp_path: Path  # noqa: F811
) -> None:
    version, _ = await _stored(world, tmp_path, VersionStatus.uploading)
    for _delivery in range(2):
        job = await _queued(
            world, "analysis.dataset_fetch_url",
            dataset_version_id=version.id, source_ref="http://x/d",
        )
        await runtime.execute(job.id)

    assert (await _kinds(world)).count("analysis.dataset_ingest") == 1
    assert (await world.reload(version)).status == VersionStatus.ready


async def test_a_cancel_before_the_upload_deletes_nothing(
    world: World, monkeypatch: pytest.MonkeyPatch, tmp_path: Path  # noqa: F811
) -> None:
    version = await world.dataset_version(VersionStatus.uploading)
    job = await _queued(
        world, "analysis.dataset_fetch_url", dataset_version_id=version.id, source_ref="http://x/d"
    )
    dataset = await world.session.get(Dataset, version.dataset_id)
    assert dataset is not None
    key = f"{world.project_id}/{dataset.id}/v1/data.csv"
    (tmp_path / "data.csv").write_bytes(CSV)
    await storage.upload_file("datasets", key, str(tmp_path / "data.csv"))
    _cancel_on_any_write(world, job, monkeypatch)

    await runtime.execute(job.id)

    assert await storage.stat_object("datasets", key) is not None
    await _assert_cancelled(world, job, version)


async def test_a_failed_cleanup_delete_still_ends_cancelled(
    world: World, monkeypatch: pytest.MonkeyPatch, tmp_path: Path  # noqa: F811
) -> None:
    version, key = await _uploaded_csv(world, tmp_path)
    job = await _queued(
        world, "analysis.dataset_ingest", dataset_version_id=version.id, object_key=key
    )
    charts = [{"key": name, "type": "bar", "title": name} for name in ("one", "two")]
    monkeypatch.setattr(ingest, "profile_file", lambda *_: ({}, [], charts))
    _cancel_on_any_write(world, job, monkeypatch)

    async def refuse(_bucket: Any, _key: str) -> None:
        raise OSError("storage is down")

    monkeypatch.setattr(storage, "delete_object", refuse)

    await runtime.execute(job.id)

    await _assert_cancelled(world, job, version)


# --- A cancel between the last check and the commit --------------------------


def _cancel_after_last_check(
    world: World, job: Job, monkeypatch: pytest.MonkeyPatch, method: str  # noqa: F811
) -> None:
    """Cancel right after `JobContext.<method>` returns."""
    real = getattr(JobContext, method)

    async def then_cancel(ctx: JobContext, *args: Any) -> Any:
        result = await real(ctx, *args)
        if (await world.reload(job)).status == JobStatus.running:
            await service.cancel_job(world.session, job)
        return result

    monkeypatch.setattr(JobContext, method, then_cancel)


async def test_a_late_cancel_of_ingest_is_seen_before_the_version_is_ready(
    world: World, monkeypatch: pytest.MonkeyPatch, tmp_path: Path  # noqa: F811
) -> None:
    version, key = await _uploaded_csv(world, tmp_path)
    job = await _queued(
        world, "analysis.dataset_ingest", dataset_version_id=version.id, object_key=key
    )
    real = JobContext.report_progress
    after_charts: list[bool] = []

    async def report(ctx: JobContext, fraction: float) -> None:
        await real(ctx, fraction)
        if fraction == 0.9:
            after_charts.append(True)

    async def check(ctx: JobContext) -> None:
        assert not await ctx.is_cancelled()
        if after_charts:
            await service.cancel_job(world.session, job)

    monkeypatch.setattr(JobContext, "report_progress", report)
    monkeypatch.setattr(JobContext, "check_cancelled", check)  # run_in_thread's too

    await runtime.execute(job.id)

    assert await storage.list_keys("viz", f"{version.id}/") == []
    await _assert_cancelled(world, job, version)


async def test_a_late_cancel_of_a_fetch_is_seen_before_the_file_is_recorded(
    world: World, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    version = await world.dataset_version(VersionStatus.uploading)
    job = await _queued(
        world, "analysis.dataset_fetch_url", dataset_version_id=version.id, source_ref="http://x/d"
    )
    keys: list[str] = []

    async def download(_url: str, directory: Path, _cancelled: Any) -> Path:
        (directory / "data.csv").write_bytes(CSV)
        return directory / "data.csv"

    real = storage.s3().upload_file

    def upload_file(path: str, bucket: str, key: str, Callback: Any) -> None:  # noqa: N803
        keys.append(key)
        real(path, bucket, key, Callback=Callback)

    monkeypatch.setattr(fetch, "_download", download)
    monkeypatch.setattr(storage.s3(), "upload_file", upload_file)
    _cancel_after_last_check(world, job, monkeypatch, "run_in_thread")

    await runtime.execute(job.id)

    assert await storage.stat_object("datasets", keys[0]) is None
    assert "analysis.dataset_ingest" not in await _kinds(world)
    await _assert_cancelled(world, job, version)


async def test_a_late_cancel_of_an_explanation_is_seen_before_the_result(
    world: World, monkeypatch: pytest.MonkeyPatch, tmp_path: Path  # noqa: F811
) -> None:
    explanation, job = await _explanation(world, monkeypatch, tmp_path)
    monkeypatch.setattr(worker, "_run_explain_script", lambda *_: {})
    real = JobContext.run_in_thread
    ran: list[Any] = []

    async def run_in_thread(ctx: JobContext, work: Any) -> Any:
        result = await real(ctx, work)
        ran.append(result)
        if result == {}:  # the script, after the two downloads
            await service.cancel_job(world.session, job)
        return result

    monkeypatch.setattr(JobContext, "run_in_thread", run_in_thread)

    await runtime.execute(job.id)

    assert ran[-1] == {}
    await _assert_cancelled(world, job, explanation)


# --- The cancel check itself failing ----------------------------------------


async def _context(world: World) -> JobContext:  # noqa: F811
    job = await world.job("analysis.explain", {}, stale=False)
    _, sessions = ingest._sessions()
    return JobContext(job.id, {}, world.project_id, sessions)


@pytest.mark.parametrize("failures", [1, runtime.CANCEL_CHECK_ATTEMPTS - 1])
async def test_a_few_failed_cancel_checks_do_not_abort_the_work(
    world: World, monkeypatch: pytest.MonkeyPatch, failures: int  # noqa: F811
) -> None:
    ctx = await _context(world)
    # One good check before the work starts, then the polls fail.
    real = JobContext._is_cancelled_in
    calls = [0]

    async def query(ctx: JobContext, session: Any, lock: bool = False) -> bool:
        calls[0] += 1
        if 1 < calls[0] <= 1 + failures:
            raise runtime.CancelCheckFailed("could not check")
        return await real(ctx, session, lock)

    monkeypatch.setattr(JobContext, "_is_cancelled_in", query)

    def work(stop: threading.Event) -> str:
        stopped = stop.wait(1.5)
        return "stopped" if stopped else "done"

    assert await ctx.run_in_thread(work) == "done"
    assert calls[0] > 1 + failures


async def test_cancel_checks_that_keep_failing_stop_the_work(
    world: World, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    ctx = await _context(world)
    stopped: list[bool] = []
    real = JobContext._is_cancelled_in
    calls = [0]

    async def query(ctx: JobContext, session: Any, lock: bool = False) -> bool:
        calls[0] += 1
        if calls[0] > 1:
            raise runtime.CancelCheckFailed("could not check")
        return await real(ctx, session, lock)

    monkeypatch.setattr(JobContext, "_is_cancelled_in", query)

    with pytest.raises(runtime.CancelCheckFailed):
        await ctx.run_in_thread(lambda stop: stopped.append(stop.wait(30)))

    assert stopped == [True]
    assert calls[0] == 1 + runtime.CANCEL_CHECK_ATTEMPTS


@pytest.mark.parametrize(
    "kind", ["analysis.dataset_fetch_url", "analysis.dataset_fetch_torchvision"]
)
async def test_a_database_error_is_not_reported_as_a_failed_fetch(
    world: World, monkeypatch: pytest.MonkeyPatch, kind: str  # noqa: F811
) -> None:
    version = await world.dataset_version(VersionStatus.uploading)
    job = await _queued(world, kind, dataset_version_id=version.id, source_ref="MNIST")

    async def download(_url: str, directory: Path, _cancelled: Any) -> Path:
        (directory / "data.csv").write_bytes(CSV)
        return directory / "data.csv"

    def zipped(_name: str, directory: Path, _stop: Any) -> Path:
        (directory / "data.zip").write_bytes(CSV)
        return directory / "data.zip"

    monkeypatch.setattr(fetch, "_download", download)
    monkeypatch.setattr(fetch, "_download_and_zip_torchvision", zipped)
    real = AsyncSession.scalar

    failures = [runtime.CANCEL_CHECK_ATTEMPTS]  # the handler's; later queries work

    async def scalar(session: AsyncSession, statement: Any, *args: Any, **kwargs: Any) -> Any:
        if "SELECT jobs.status" in str(statement) and failures[0]:
            failures[0] -= 1
            raise OSError("database gone")  # as a refused connection arrives
        return await real(session, statement, *args, **kwargs)

    monkeypatch.setattr(AsyncSession, "scalar", scalar)

    await runtime.execute(job.id)

    await world.reload(version)
    assert version.status == VersionStatus.failed
    assert version.error is not None and "Could not fetch" not in version.error
    assert "cancelled" in version.error


async def test_cancelling_the_waiting_task_stops_the_work_first(
    world: World  # noqa: F811
) -> None:
    ctx = await _context(world)
    started = threading.Event()
    finished: list[bool] = []

    def work(stop: threading.Event) -> None:
        started.set()
        stopped = stop.wait(30)
        time.sleep(0.2)  # winding down
        finished.append(stopped)

    task = asyncio.create_task(ctx.run_in_thread(work))
    assert await asyncio.to_thread(started.wait, 30)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert finished == [True]
