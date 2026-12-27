"""Non-upload dataset sources (R4.1, FR-3.2): a public URL or a torchvision
built-in. Both feed the exact same ingest pipeline a browser upload does
(`datasets/ingest.py`'s `analysis.dataset_ingest`) — this module's only job
is turning "a URL" or "a dataset name" into one object sitting in the
`datasets` bucket, in a format `analyze_file` already understands.

Hugging Face dataset ids are deliberately out of scope: real HF datasets
vary wildly in storage format (parquet, arrow shards, imagefolder, jsonl,
...), so a "simple CSV at the repo root" assumption would silently fail for
most real datasets — a narrow implementation for a new, non-trivial
dependency (`huggingface_hub` or `datasets`). The URL source already covers
the common case anyway: every Hugging Face dataset file has a direct,
stable download URL (`https://huggingface.co/datasets/<id>/resolve/main/
<path>`), so pulling a specific file from one needs nothing beyond what's
built here.
"""

import asyncio
import io
import tempfile
import uuid
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from studio_api import quotas
from studio_api.datasets.ingest import IngestError
from studio_api.datasets.service import ALLOWED_EXTENSIONS, MAX_DATASET_BYTES
from studio_api.jobs.runtime import JobContext, job_handler
from studio_api.jobs.service import enqueue_job
from studio_api.models import Dataset, DatasetVersion, VersionStatus
from studio_api.storage import service as storage

# Small, well-known, consistently (image, label)-shaped — a deliberately
# short allowlist rather than "any name torchvision.datasets happens to
# export", since many of those need dataset-specific constructor args this
# generic path can't guess (and some have no `download=True` support at all).
SUPPORTED_TORCHVISION_DATASETS = ("MNIST", "FashionMNIST", "KMNIST", "CIFAR10", "CIFAR100")

DOWNLOAD_TIMEOUT_SECONDS = 300.0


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


def _filename_from_url(url: str, content_type: str | None) -> str:
    name = Path(urlsplit(url).path).name
    if name and "." in name:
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

    await storage.upload_file("datasets", object_key, str(local_path))

    async with sessions() as session:
        version = await session.get(DatasetVersion, version_id)
        assert version is not None
        version.storage_prefix = "/".join(object_key.split("/")[:-1])
        version.size_bytes = size
        session.add(version)
        await session.commit()
        await enqueue_job(
            session, "analysis.dataset_ingest",
            {"dataset_version_id": str(version_id), "object_key": object_key},
            project_id=project_id,
        )


@job_handler("analysis.dataset_fetch_url")
async def fetch_from_url(ctx: JobContext) -> None:
    version_id = uuid.UUID(str(ctx.args["dataset_version_id"]))
    url = str(ctx.args["source_ref"])
    engine, sessions = _sessions()
    try:
        async with sessions() as session:
            version = await session.get(DatasetVersion, version_id)
            assert version is not None
            dataset = await session.get(Dataset, version.dataset_id)
            assert dataset is not None
            project_id, dataset_id, ver_num = dataset.project_id, dataset.id, version.version

        try:
            with tempfile.TemporaryDirectory() as tmp:
                local_path = await asyncio.to_thread(_download_url_sync, url, Path(tmp))
                await ctx.report_progress(0.5)
                object_key = f"{project_id}/{dataset_id}/v{ver_num}/{local_path.name}"
                await _finish_fetch(sessions, version_id, project_id, local_path, object_key)
        except (httpx.HTTPError, IngestError) as exc:
            await _mark_failed(sessions, version_id, f"Could not fetch {url}: {exc}")
    finally:
        await engine.dispose()


def _download_url_sync(url: str, workspace: Path) -> Path:
    """Sync by design (run via asyncio.to_thread), matching this codebase's
    own convention for anything that mixes network/disk I/O with CPU work
    (training/executor.py, explain/predict.py) rather than hand-rolling
    async file writes alongside an async HTTP stream."""
    client = httpx.Client(follow_redirects=True, timeout=DOWNLOAD_TIMEOUT_SECONDS)
    with client, client.stream("GET", url) as response:
        response.raise_for_status()
        content_type = response.headers.get("content-type")
        filename = _filename_from_url(url, content_type)
        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            raise IngestError(
                f"Unsupported file type {suffix or '(none)'} — "
                f"allowed: {sorted(ALLOWED_EXTENSIONS)}"
            )
        local_path = workspace / filename
        size = 0
        with open(local_path, "wb") as fh:
            for chunk in response.iter_bytes():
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


def write_image_dataset_as_zip(dataset: Any, classes: list[str], zip_path: Path) -> int:
    """Writes an (image, label)-yielding dataset — a real torchvision
    dataset, or in tests a synthetic one (`torchvision.datasets.FakeData`,
    which needs no network and no real download) — as a folder-per-class
    zip, matching `datasets/ingest.py`'s own convention for image zips
    exactly. Returns the sample count."""
    count = 0
    with zipfile.ZipFile(zip_path, "w") as zf:
        for idx, (image, label) in enumerate(dataset):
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


def _download_and_zip_torchvision(name: str, workspace: Path) -> Path:
    cls = _resolve_torchvision_class(name)
    dataset = cls(root=str(workspace), train=True, download=True)
    classes = [str(c) for c in getattr(dataset, "classes", None) or range(1000)]
    zip_path = workspace / "data.zip"
    write_image_dataset_as_zip(dataset, classes, zip_path)
    return zip_path


@job_handler("analysis.dataset_fetch_torchvision")
async def fetch_from_torchvision(ctx: JobContext) -> None:
    version_id = uuid.UUID(str(ctx.args["dataset_version_id"]))
    name = str(ctx.args["source_ref"])
    engine, sessions = _sessions()
    try:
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
                zip_path = await asyncio.to_thread(_download_and_zip_torchvision, name, Path(tmp))
                await ctx.report_progress(0.6)
                object_key = f"{project_id}/{dataset_id}/v{ver_num}/data.zip"
                await _finish_fetch(sessions, version_id, project_id, zip_path, object_key)
        except IngestError as exc:
            await _mark_failed(sessions, version_id, str(exc))
        except Exception as exc:  # noqa: BLE001 — a torchvision/network failure, not our bug
            await _mark_failed(sessions, version_id, f"Could not fetch {name!r}: {exc}")
    finally:
        await engine.dispose()
