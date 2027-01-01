"""Non-upload dataset sources (R4.1, FR-3.2): a public URL, a torchvision
built-in or a Hugging Face dataset. All feed the exact same ingest pipeline a browser upload does
(`datasets/ingest.py`'s `analysis.dataset_ingest`) — this module's only job
is turning "a URL" or "a dataset name" into one object sitting in the
`datasets` bucket, in a format `analyze_file` already understands.

What to take from a Hugging Face dataset, and its conversion, are in
`datasets/huggingface.py`. Only public datasets: no access token is sent.
"""

import asyncio
import contextlib
import io
import json
import socket
import tempfile
import threading
import time
import uuid
import zipfile
from collections.abc import Awaitable, Callable, Collection
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlsplit

import httpx
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from studio_api import quotas
from studio_api.datasets import huggingface
from studio_api.datasets.ingest import (
    IngestError,
    discard_cancelled,
    job_exists,
    stop_transfer,
)
from studio_api.datasets.service import ALLOWED_EXTENSIONS, MAX_DATASET_BYTES
from studio_api.errors import ApiError
from studio_api.jobs.runtime import (
    CancelCheckFailed,
    JobCancelled,
    JobContext,
    job_handler,
)
from studio_api.jobs.service import enqueue_job
from studio_api.models import Dataset, DatasetVersion, VersionStatus
from studio_api.safe_http import BlockedURLError, public_client
from studio_api.storage import service as storage

# Small, well-known, consistently (image, label)-shaped — a deliberately
# short allowlist rather than "any name torchvision.datasets happens to
# export", since many of those need dataset-specific constructor args this
# generic path can't guess (and some have no `download=True` support at all).
SUPPORTED_TORCHVISION_DATASETS = ("MNIST", "FashionMNIST", "KMNIST", "CIFAR10", "CIFAR100")

DOWNLOAD_TIMEOUT_SECONDS = 300.0  # one connect or read
# The whole download. A 10 GB file needs about 12 Mbit/s to finish in this.
DOWNLOAD_DEADLINE_SECONDS = 2 * 60 * 60.0
WATCH_SECONDS = 2.0  # how often the deadline and the job's cancel are checked
MAX_FILENAME_BYTES = 150

HUGGINGFACE_API = "https://datasets-server.huggingface.co"
MAX_ANSWER_BYTES = 20 * 1024**2  # of that API


def _sessions() -> tuple[Any, async_sessionmaker[AsyncSession]]:
    from studio_api.datasets.ingest import _sessions as make

    return make()


async def _mark_failed(
    sessions: async_sessionmaker[AsyncSession], version_id: uuid.UUID, message: str
) -> None:
    async with sessions() as session:
        version = await session.get(DatasetVersion, version_id)
        if version is not None:
            version.status = VersionStatus.failed
            version.error = message[:2000]
            session.add(version)
            await session.commit()


def _fetch_failure(exc: Exception) -> str:
    """What the version shows. Transport errors carry addresses and socket
    detail from the server's side, so those are not repeated."""
    if isinstance(exc, IngestError | BlockedURLError):
        return str(exc)
    if isinstance(exc, httpx.HTTPStatusError):
        return f"the server answered {exc.response.status_code}."
    if isinstance(exc, httpx.TooManyRedirects):
        return "too many redirects."
    if isinstance(exc, OSError):  # names a path on the worker
        return "the downloaded file could not be saved."
    return "the server could not be reached or the download was interrupted."


def _filename_from_url(url: str, content_type: str | None) -> str:
    name = Path(urlsplit(url).path).name
    if name and "." in name:
        suffix = Path(name).suffix
        if suffix.lower() in ALLOWED_EXTENSIONS:  # otherwise refused anyway
            room = MAX_FILENAME_BYTES - len(suffix)
            stem = name.removesuffix(suffix).encode()[:room].decode(errors="ignore")
            return stem + suffix
        return name
    ext = {
        "text/csv": ".csv",
        "application/json": ".json",
        "application/x-ndjson": ".jsonl",
        "application/zip": ".zip",
        "audio/wav": ".wav",
        "audio/x-wav": ".wav",
        "audio/mpeg": ".mp3",
        "audio/flac": ".flac",
        "video/mp4": ".mp4",
        "video/webm": ".webm",
        "video/quicktime": ".mov",
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/webp": ".webp",
    }.get((content_type or "").split(";")[0].strip(), "")
    return f"data{ext or '.csv'}"


async def _finish_fetch(
    ctx: JobContext,
    sessions: async_sessionmaker[AsyncSession],
    version_id: uuid.UUID,
    project_id: uuid.UUID,
    local_path: Path,
    object_key: str,
) -> None:
    """Shared tail end for every fetch source: quota-check the downloaded
    bytes, upload, point the version at the real object, and chain into the
    same ingest job a browser upload triggers."""
    size = await asyncio.to_thread(lambda: local_path.stat().st_size)
    async with sessions() as session:
        try:
            await quotas.check_storage_quota(session, project_id, additional_bytes=size)
        except Exception as exc:  # noqa: BLE001 — surfaced on the version, not raised bare
            raise IngestError(str(exc)) from exc

    wrote = threading.Event()

    def upload(stop: threading.Event) -> None:
        wrote.set()
        storage.s3().upload_file(
            str(local_path), "datasets", object_key, Callback=stop_transfer(stop)
        )

    try:
        await ctx.run_in_thread(upload)
        async with sessions() as session:
            await ctx.check_cancelled_in(session)
            version = await session.get(DatasetVersion, version_id)
            assert version is not None
            version.storage_prefix = "/".join(object_key.split("/")[:-1])
            version.size_bytes = size
            session.add(version)
            await session.commit()
    except JobCancelled:
        if wrote.is_set():
            await discard_cancelled(
                sessions, version_id, "datasets", [object_key],
                lambda found: found.size_bytes is not None,
            )
        raise
    # From here a cancel is too late: the file is recorded, so ingest runs.
    await _queue_ingest(sessions, version_id, project_id, object_key)


async def _queue_ingest(
    sessions: async_sessionmaker[AsyncSession],
    version_id: uuid.UUID,
    project_id: uuid.UUID,
    object_key: str,
) -> None:
    async with sessions() as session:
        await enqueue_job(
            session, "analysis.dataset_ingest",
            {"dataset_version_id": str(version_id), "object_key": object_key},
            project_id=project_id,
        )


async def _already_stored(
    ctx: JobContext, sessions: async_sessionmaker[AsyncSession], version_id: uuid.UUID
) -> bool:
    """True if an earlier delivery of this job stored the file, so there is
    nothing to fetch. It may have died before queuing ingest."""
    async with sessions() as session:
        version = await session.get(DatasetVersion, version_id)
    if version is None or version.size_bytes is None:
        return False
    if version.status == VersionStatus.uploading and not await job_exists(
        sessions, "analysis.dataset_ingest", version_id
    ):
        assert ctx.project_id is not None
        await ctx.check_cancelled()
        [object_key] = await storage.list_keys("datasets", f"{version.storage_prefix}/")
        await _queue_ingest(sessions, version_id, ctx.project_id, object_key)
    return True


@job_handler("analysis.dataset_fetch_url")
async def fetch_from_url(ctx: JobContext) -> None:
    version_id = uuid.UUID(str(ctx.args["dataset_version_id"]))
    url = str(ctx.args["source_ref"])
    engine, sessions = _sessions()
    try:
        if await _already_stored(ctx, sessions, version_id):
            return
        async with sessions() as session:
            version = await session.get(DatasetVersion, version_id)
            assert version is not None
            dataset = await session.get(Dataset, version.dataset_id)
            assert dataset is not None
            project_id, dataset_id, ver_num = dataset.project_id, dataset.id, version.version

        try:
            with tempfile.TemporaryDirectory() as tmp:
                local_path = await _download(url, Path(tmp), ctx.is_cancelled)
                await ctx.report_progress(0.5)
                object_key = f"{project_id}/{dataset_id}/v{ver_num}/{local_path.name}"
                await _finish_fetch(
                    ctx, sessions, version_id, project_id, local_path, object_key
                )
        except (httpx.HTTPError, httpx.InvalidURL, IngestError, OSError) as exc:
            message = f"Could not fetch {url}: {_fetch_failure(exc)}"
            await _mark_failed(sessions, version_id, message)
    finally:
        await engine.dispose()


class _Abort:
    """Stops a download from another thread. Shutting its socket down wakes a
    read that a slow server could otherwise keep alive forever, whether it is
    dripping the TLS handshake, the headers or the body."""

    def __init__(self) -> None:
        self.stopped = False
        self._sockets: list[socket.socket] = []
        self._lock = threading.Lock()

    def trace(self, event: str, info: dict[str, Any]) -> None:
        """httpcore's trace hook, the one place that hands over the socket."""
        if event == "connection.connect_tcp.complete":
            # A duplicate: TLS takes the original socket over before its
            # handshake, and this one still reaches the same connection.
            sock = info["return_value"].get_extra_info("socket").dup()
            with self._lock:
                self._sockets.append(sock)
            if self.stopped:
                self.stop()

    def close(self) -> None:
        with self._lock:
            for sock in self._sockets:
                sock.close()
            self._sockets.clear()

    def stop(self) -> None:
        with self._lock:
            self.stopped = True
            for sock in self._sockets:
                with contextlib.suppress(OSError):  # already closed
                    sock.shutdown(socket.SHUT_RDWR)


async def _download(
    url: str,
    workspace: Path,
    is_cancelled: Callable[[], Awaitable[bool]],
    allowed: Collection[str] = ALLOWED_EXTENSIONS,
    deadline: float | None = None,
) -> Path:
    """`_download_url_sync` under a total deadline and the job's cancel."""
    abort = _Abort()
    if deadline is None:
        deadline = time.monotonic() + DOWNLOAD_DEADLINE_SECONDS
    task = asyncio.create_task(
        asyncio.to_thread(_download_url_sync, url, workspace, abort, allowed)
    )
    cancelled = False
    try:
        while not (await asyncio.wait({task}, timeout=WATCH_SECONDS))[0]:
            if time.monotonic() > deadline:
                abort.stop()
            elif await is_cancelled():
                cancelled = True
                abort.stop()
    except BaseException:  # never leave the thread downloading with no watcher
        abort.stop()
        raise
    finally:
        if task.done():
            abort.close()
        else:
            task.add_done_callback(lambda _: abort.close())
    if abort.stopped:
        task.exception()  # whatever the cut connection caused, if anything
        if cancelled:
            raise JobCancelled()
        raise IngestError("the download took too long.")
    return task.result()


def _download_url_sync(
    url: str,
    workspace: Path,
    abort: _Abort | None = None,
    allowed: Collection[str] = ALLOWED_EXTENSIONS,
) -> Path:
    """Sync by design (run via asyncio.to_thread), matching this codebase's
    own convention for anything that mixes network/disk I/O with CPU work
    (training/executor.py, explain/predict.py) rather than hand-rolling
    async file writes alongside an async HTTP stream."""
    abort = abort or _Abort()
    client = public_client(timeout=DOWNLOAD_TIMEOUT_SECONDS)
    # No compression: a few hundred bytes of it can expand past any limit
    # before the size check below sees the first chunk.
    with client, client.stream(
        "GET",
        url,
        headers={"Accept-Encoding": "identity"},
        extensions={"trace": abort.trace},
    ) as response:
        response.raise_for_status()
        encoding = response.headers.get("content-encoding", "").strip().lower()
        if encoding not in ("", "identity"):
            raise IngestError(
                f"the server compressed the file (Content-Encoding: {encoding[:40]}) "
                "although asked not to. Use a URL that serves it as it is."
            )
        content_type = response.headers.get("content-type")
        filename = _filename_from_url(url, content_type)
        suffix = Path(filename).suffix.lower()
        if suffix not in allowed:
            raise IngestError(
                f"Unsupported file type {suffix or '(none)'} — "
                f"allowed: {sorted(allowed)}"
            )
        local_path = workspace / filename
        size = 0
        with open(local_path, "wb") as fh:
            for chunk in response.iter_raw():
                if abort.stopped:
                    break
                size += len(chunk)
                if size > MAX_DATASET_BYTES:
                    raise IngestError("Download exceeds the 10 GB dataset size limit.")
                fh.write(chunk)
        return local_path


def _resolve_torchvision_class(name: str) -> type:
    if name not in SUPPORTED_TORCHVISION_DATASETS:
        raise IngestError(
            f"Unsupported torchvision dataset {name!r} — supported: "
            f"{', '.join(SUPPORTED_TORCHVISION_DATASETS)}"
        )
    import torchvision.datasets as tv_datasets

    return getattr(tv_datasets, name)  # type: ignore[no-any-return]


def write_image_dataset_as_zip(
    dataset: Any, classes: list[str], zip_path: Path, stop: threading.Event | None = None
) -> int:
    """Writes an (image, label)-yielding dataset — a real torchvision
    dataset, or in tests a synthetic one (`torchvision.datasets.FakeData`,
    which needs no network and no real download) — as a folder-per-class
    zip, matching `datasets/ingest.py`'s own convention for image zips
    exactly. Returns the sample count."""
    count = 0
    with zipfile.ZipFile(zip_path, "w") as zf:
        for idx, (image, label) in enumerate(dataset):
            if stop is not None and stop.is_set():
                raise JobCancelled()
            class_name = (
                classes[label]
                if isinstance(label, int) and 0 <= label < len(classes)
                else str(label)
            )
            buffer = io.BytesIO()
            image.convert("RGB").save(buffer, format="PNG")
            zf.writestr(f"{class_name}/{idx}.png", buffer.getvalue())
            count += 1
    return count


def _download_and_zip_torchvision(name: str, workspace: Path, stop: threading.Event) -> Path:
    cls = _resolve_torchvision_class(name)
    dataset = cls(root=str(workspace), train=True, download=True)
    classes = [str(c) for c in getattr(dataset, "classes", None) or range(1000)]
    zip_path = workspace / "data.zip"
    write_image_dataset_as_zip(dataset, classes, zip_path, stop)
    return zip_path


@job_handler("analysis.dataset_fetch_torchvision")
async def fetch_from_torchvision(ctx: JobContext) -> None:
    version_id = uuid.UUID(str(ctx.args["dataset_version_id"]))
    name = str(ctx.args["source_ref"])
    engine, sessions = _sessions()
    try:
        if await _already_stored(ctx, sessions, version_id):
            return
        async with sessions() as session:
            version = await session.get(DatasetVersion, version_id)
            assert version is not None
            dataset_row = await session.get(Dataset, version.dataset_id)
            assert dataset_row is not None
            project_id = dataset_row.project_id
            dataset_id = dataset_row.id
            ver_num = version.version

        try:
            with tempfile.TemporaryDirectory() as tmp:
                # torchvision's own download cannot be interrupted; a cancel
                # takes effect when it returns.
                zip_path = await ctx.run_in_thread(
                    lambda stop: _download_and_zip_torchvision(name, Path(tmp), stop)
                )
                await ctx.report_progress(0.6)
                object_key = f"{project_id}/{dataset_id}/v{ver_num}/data.zip"
                await _finish_fetch(
                    ctx, sessions, version_id, project_id, zip_path, object_key
                )
        except (JobCancelled, CancelCheckFailed):
            raise
        except IngestError as exc:
            await _mark_failed(sessions, version_id, str(exc))
        except Exception as exc:  # noqa: BLE001 — a torchvision/network failure, not our bug
            await _mark_failed(sessions, version_id, f"Could not fetch {name!r}: {exc}")
    finally:
        await engine.dispose()


async def _ask_huggingface(
    params: dict[str, str], directory: Path, is_cancelled: Callable[[], Awaitable[bool]]
) -> dict[str, Any]:
    """Which Parquet files a dataset has, per subset and split. With a
    "config", also that subset's column types."""
    await asyncio.to_thread(directory.mkdir)
    try:
        path = await _download(
            f"{HUGGINGFACE_API}/parquet?{urlencode(params)}", directory, is_cancelled, {".json"}
        )
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in (401, 403, 404):
            raise IngestError(
                "there is no public dataset with that name. It may be private, gated or "
                "renamed. Use the full name from its page, such as ylecun/mnist."
            ) from exc
        if exc.response.status_code in (429, 503):
            raise IngestError("Hugging Face is busy. Try again in a few minutes.") from exc
        raise IngestError("Hugging Face has no converted copy of this dataset.") from exc
    if path.stat().st_size > MAX_ANSWER_BYTES:
        raise IngestError("Hugging Face's answer could not be read.")
    try:
        answer = json.loads(path.read_bytes())
        if not isinstance(answer["parquet_files"], list):
            raise TypeError
    except (ValueError, KeyError, TypeError) as exc:
        raise IngestError("Hugging Face's answer could not be read.") from exc
    return answer  # type: ignore[no-any-return]


async def _download_huggingface(
    ref: huggingface.Ref, tmp: Path, ctx: JobContext, project_id: uuid.UUID,
    sessions: async_sessionmaker[AsyncSession],
) -> Path:
    """One split as a file ingest understands."""
    answer = await _ask_huggingface({"dataset": ref.dataset}, tmp / "subsets", ctx.is_cancelled)
    config = huggingface.pick_config(ref, answer["parquet_files"])
    answer = await _ask_huggingface(
        {"dataset": ref.dataset, "config": config}, tmp / "subset", ctx.is_cancelled
    )
    source = huggingface.pick_files(ref, config, answer)
    if source.size > MAX_DATASET_BYTES:
        raise IngestError("it exceeds the 10 GB dataset size limit.")
    async with sessions() as session:
        try:  # before the download; the converted file is checked again
            await quotas.check_storage_quota(session, project_id, additional_bytes=source.size)
        except ApiError as exc:
            raise IngestError(exc.message) from exc

    files: list[Path] = []
    deadline = time.monotonic() + DOWNLOAD_DEADLINE_SECONDS
    for number, url in enumerate(source.urls):
        directory = tmp / str(number)  # every subset and split has a 0000.parquet
        directory.mkdir()
        files.append(await _download(url, directory, ctx.is_cancelled, {".parquet"}, deadline))
        await ctx.report_progress(0.5 * (number + 1) / len(source.urls))
    return await ctx.run_in_thread(
        lambda stop: huggingface.convert(
            files, answer.get("features") or {}, tmp, MAX_DATASET_BYTES, stop
        )
    )


@job_handler("analysis.dataset_fetch_huggingface")
async def fetch_from_huggingface(ctx: JobContext) -> None:
    version_id = uuid.UUID(str(ctx.args["dataset_version_id"]))
    source_ref = str(ctx.args["source_ref"])
    engine, sessions = _sessions()
    try:
        if await _already_stored(ctx, sessions, version_id):
            return
        async with sessions() as session:
            version = await session.get(DatasetVersion, version_id)
            assert version is not None
            dataset = await session.get(Dataset, version.dataset_id)
            assert dataset is not None
            project_id, dataset_id, ver_num = dataset.project_id, dataset.id, version.version

        ref = huggingface.parse_ref(source_ref)  # checked when the dataset was created
        try:
            with tempfile.TemporaryDirectory() as tmp:
                local_path = await _download_huggingface(
                    ref, Path(tmp), ctx, project_id, sessions
                )
                await ctx.report_progress(0.6)
                object_key = f"{project_id}/{dataset_id}/v{ver_num}/{local_path.name}"
                await _finish_fetch(
                    ctx, sessions, version_id, project_id, local_path, object_key
                )
        except (httpx.HTTPError, httpx.InvalidURL, IngestError, OSError) as exc:
            message = f"Could not import {ref.dataset}: {_fetch_failure(exc)}"
            await _mark_failed(sessions, version_id, message)
    finally:
        await engine.dispose()
