"""Dataset ingest job (analysis queue): schema inference + modality detection.

FR-3.3 (partial: schema/dtypes/counts — deep profiling is work package 2.3)
and the zip-safety checks from docs/08-security.md §4 (path traversal,
entry-count and expansion-ratio bombs).
"""

import logging
import tempfile
import threading
import uuid
import zipfile
from collections.abc import Callable
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from studio_api.agent import llm_client
from studio_api.datasets import layouts, media, profilers
from studio_api.events.service import emit
from studio_api.jobs.runtime import JobCancelled, JobContext, job_handler
from studio_api.jobs.service import enqueue_job
from studio_api.models import (
    Dataset,
    DatasetAnalysis,
    DatasetVersion,
    Job,
    Modality,
    VersionStatus,
)
from studio_api.settings import get_settings
from studio_api.storage import service as storage
from studio_api.storage.service import Bucket

logger = logging.getLogger("studio.datasets")

MAX_ZIP_ENTRIES = 100_000  # MNIST, a built-in source, has 60,000
MAX_UNCOMPRESSED_BYTES = 20 * 1024**3
MAX_COMPRESSION_RATIO = 200  # zip-bomb heuristic

IMAGE_EXTENSIONS = profilers.IMAGE_EXTENSIONS
AUDIO_EXTENSIONS = media.AUDIO_EXTENSIONS
VIDEO_EXTENSIONS = media.VIDEO_EXTENSIONS
TEXT_EXTENSIONS = {".txt", ".md"}

# Media kind of an archive member, by extension; the kind with the most
# members decides a zip's modality (R4.2).
_MEDIA_KINDS: dict[str, Modality] = {
    **{ext: Modality.image for ext in IMAGE_EXTENSIONS},
    **{ext: Modality.audio for ext in AUDIO_EXTENSIONS},
    **{ext: Modality.video for ext in VIDEO_EXTENSIONS},
}


class IngestError(Exception):
    """User-visible ingest failure (bad file, unsafe archive, ...)."""


def _sessions() -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(get_settings().database_url, poolclass=NullPool)
    return engine, async_sessionmaker(engine, expire_on_commit=False)


def stop_transfer(stop: threading.Event) -> Callable[[int], None]:
    """A boto3 transfer `Callback` that aborts the transfer once `stop` is set."""

    def check(_bytes: int) -> None:
        if stop.is_set():
            raise JobCancelled()

    return check


async def download_file(ctx: JobContext, bucket: Bucket, key: str, path: Path) -> None:
    """`storage.download_to` that a cancel of the job interrupts."""
    await ctx.run_in_thread(
        lambda stop: storage.s3().download_file(
            bucket, key, str(path), Callback=stop_transfer(stop)
        )
    )


async def job_exists(
    sessions: async_sessionmaker[AsyncSession], kind: str, version_id: uuid.UUID
) -> bool:
    async with sessions() as session:
        found = await session.scalar(
            select(Job.id)
            .where(Job.kind == kind, Job.args["dataset_version_id"].astext == str(version_id))
            .limit(1)
        )
    return found is not None


async def discard_cancelled(
    sessions: async_sessionmaker[AsyncSession],
    version_id: uuid.UUID,
    bucket: Bucket,
    keys: list[str],
    in_use: Callable[[DatasetVersion], bool],
) -> None:
    """Delete what a cancelled delivery wrote, unless the version shows that
    another delivery has recorded it since. Never raises: the caller is about
    to re-raise the cancel."""
    try:
        async with sessions() as session:
            version = await session.get(DatasetVersion, version_id)
        if version is not None and in_use(version):
            return
        for key in keys:
            await storage.delete_object(bucket, key)
    except Exception:  # noqa: BLE001 — a leftover object is better than a lost cancel
        logger.warning("could not clean up after a cancelled job: %s", keys, exc_info=True)


@job_handler("analysis.dataset_ingest")
async def ingest_dataset(ctx: JobContext) -> None:
    version_id = uuid.UUID(str(ctx.args["dataset_version_id"]))
    object_key = str(ctx.args["object_key"])
    engine, sessions = _sessions()
    try:
        async with sessions() as session:
            found = await session.get(DatasetVersion, version_id)
        if found is not None and found.status == VersionStatus.ready:
            # An earlier delivery finished; it may have died before the report.
            await _queue_report(sessions, ctx, version_id)
            return

        await ctx.report_progress(0.1)
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / Path(object_key).name
            await download_file(ctx, "datasets", object_key, local)
            await ctx.report_progress(0.5)

            try:
                modality, num_samples, schema_info = analyze_file(local)
            except IngestError as exc:
                await _mark(sessions, version_id, VersionStatus.failed, error=str(exc))
                await _emit_status(sessions, ctx, version_id, "failed")
                raise  # job is failed too; the error is user-visible on both

            await ctx.check_cancelled()
            await ctx.report_progress(0.6)
            # Deep profiling (FR-3.3/3.4). Best-effort: a profiler crash must
            # not fail an otherwise valid dataset.
            try:
                summary, findings, charts = profile_file(modality, local, schema_info)
            except Exception:  # noqa: BLE001
                summary, findings, charts = {}, [
                    profilers.finding(
                        "profiling_failed", "info",
                        "Deep profiling did not complete; basic schema is available.",
                    )
                ], []

        written: list[str] = []
        try:
            viz_manifest = await _upload_charts(ctx, version_id, charts, written)
            await ctx.report_progress(0.9)
            await ctx.check_cancelled()

            async with sessions() as session:
                await ctx.check_cancelled_in(session)
                version = await session.get(DatasetVersion, version_id)
                if version is None:
                    raise IngestError("dataset version disappeared during ingest")
                version.num_samples = num_samples
                version.schema_info = schema_info
                version.status = VersionStatus.ready
                session.add(version)
                session.add(
                    DatasetAnalysis(
                        dataset_version_id=version_id,
                        job_id=ctx.job_id,
                        summary=summary,
                        findings=findings,
                        viz_manifest=viz_manifest,
                    )
                )
                await session.execute(
                    update(Dataset)
                    .where(Dataset.id == version.dataset_id)
                    .values(modality=modality)
                )
                await session.commit()
        except JobCancelled:
            await discard_cancelled(
                sessions, version_id, "viz", written,
                lambda found: found.status == VersionStatus.ready,
            )
            raise
        await _emit_status(sessions, ctx, version_id, "ready", findings=len(findings))

        await _queue_report(sessions, ctx, version_id)
    finally:
        await engine.dispose()


async def _queue_report(
    sessions: async_sessionmaker[AsyncSession], ctx: JobContext, version_id: uuid.UUID
) -> None:
    """Chain the AI report when a provider key is configured (FR-3.5). Without
    one the platform degrades gracefully — data still works."""
    kind = "analysis.dataset_report"
    if not llm_client.is_configured() or await job_exists(sessions, kind, version_id):
        return
    async with sessions() as session:
        await enqueue_job(
            session, kind, {"dataset_version_id": str(version_id)}, project_id=ctx.project_id
        )


async def _upload_charts(
    ctx: JobContext, version_id: uuid.UUID, charts: list[dict[str, Any]], written: list[str]
) -> dict[str, Any] | None:
    """Chart payloads to object storage (FR-4.2: browsers get precomputed
    summaries, never raw data). Best-effort like profiling."""
    try:
        manifest_charts = []
        for chart in charts:
            await ctx.check_cancelled()
            key = f"{version_id}/{chart['key']}.json"
            written.append(key)
            await storage.put_json("viz", key, chart)
            manifest_charts.append(
                {"key": chart["key"], "type": chart["type"], "title": chart["title"]}
            )
    except JobCancelled:
        raise
    except Exception:  # noqa: BLE001
        return None
    return {"charts": manifest_charts} if manifest_charts else None


async def _mark(
    sessions: async_sessionmaker[AsyncSession],
    version_id: uuid.UUID,
    status: VersionStatus,
    error: str | None = None,
) -> None:
    async with sessions() as session:
        await session.execute(
            update(DatasetVersion)
            .where(DatasetVersion.id == version_id)
            .values(status=status, error=error)
        )
        await session.commit()


async def _emit_status(
    sessions: async_sessionmaker[AsyncSession],
    ctx: JobContext,
    version_id: uuid.UUID,
    status: str,
    findings: int | None = None,
) -> None:
    if ctx.project_id is None:
        return
    payload: dict[str, Any] = {"dataset_version_id": str(version_id), "status": status}
    if findings is not None:
        payload["findings"] = findings
    async with sessions() as session:
        await emit(
            session,
            event="dataset.version_status",
            project_id=ctx.project_id,
            payload=payload,
        )


def profile_file(
    modality: Modality, path: Path, schema_info: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    if modality == Modality.tabular:
        return profilers.profile_tabular(path)
    if modality == Modality.text:
        fields = schema_info.get("fields") or []
        jsonl_field = "text" if schema_info.get("kind") == "jsonl" and "text" in fields else None
        return profilers.profile_text_lines(path, jsonl_field)
    media_profilers = {
        Modality.image: (profilers.profile_images, "images"),
        Modality.audio: (profilers.profile_audio, "clips"),
        Modality.video: (profilers.profile_video, "videos"),
    }
    if modality not in media_profilers:
        return {}, [], []
    profile, noun = media_profilers[modality]
    if schema_info.get("kind") == layouts.SEGMENTATION:
        # Masks are labels, not pictures of the data.
        profile = partial(profilers.profile_images, skip_folder="masks")
    summary, findings, charts = profile(path)
    class_counts = schema_info.get("class_counts") or {}
    findings.extend(profilers.image_class_findings(class_counts, noun))
    if class_counts:
        charts.append(profilers.class_distribution_chart(class_counts))
    return summary, findings, charts


# --- File analysis ----------------------------------------------------------


def analyze_file(path: Path) -> tuple[Modality, int, dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return _analyze_csv(path)
    if suffix == ".zip":
        return _analyze_zip(path)
    if suffix in (".json", ".jsonl"):
        return _analyze_jsonl(path)
    if suffix in TEXT_EXTENSIONS:
        text = path.read_text(encoding="utf-8", errors="replace")
        lines = [ln for ln in text.splitlines() if ln.strip()]
        return Modality.text, len(lines), {"kind": "plain_text", "non_empty_lines": len(lines)}
    if suffix in IMAGE_EXTENSIONS:
        return _analyze_single_image(path)
    if suffix in AUDIO_EXTENSIONS or suffix in VIDEO_EXTENSIONS:
        # A single clip (R4.2). Its header is probed by the profiler, and a
        # format the probe can't read is reported there rather than failing
        # here — the file is still a valid one-sample dataset.
        modality = _MEDIA_KINDS[suffix]
        return modality, 1, {"kind": f"{modality.value}_file", "format": suffix[1:]}
    raise IngestError(f"Unsupported dataset file type: {suffix}")


def _analyze_single_image(path: Path) -> tuple[Modality, int, dict[str, Any]]:
    from PIL import Image

    try:
        with Image.open(path) as img:
            width, height = img.size
            mode, image_format = img.mode, img.format
            img.verify()
    except Exception as exc:  # noqa: BLE001 — surfaced to the user
        raise IngestError(f"Could not decode image: {type(exc).__name__}: {exc}") from exc
    return (
        Modality.image,
        1,
        {
            "kind": "image_file",
            "format": (image_format or path.suffix[1:]).lower(),
            "width": width,
            "height": height,
            "mode": mode,
        },
    )


def _analyze_csv(path: Path) -> tuple[Modality, int, dict[str, Any]]:
    import pandas as pd

    try:
        frame = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001 — surfaced to the user
        raise IngestError(f"Could not parse CSV: {type(exc).__name__}: {exc}") from exc
    if frame.empty:
        raise IngestError("CSV contains no rows.")
    columns = [
        {
            "name": str(col),
            "dtype": str(frame[col].dtype),
            "null_count": int(frame[col].isna().sum()),
            "unique_count": int(frame[col].nunique()),
        }
        for col in frame.columns
    ]
    return (
        Modality.tabular,
        int(len(frame)),
        {"kind": "tabular", "columns": columns, "num_columns": len(columns)},
    )


def _analyze_jsonl(path: Path) -> tuple[Modality, int, dict[str, Any]]:
    import json

    keys: set[str] = set()
    count = 0
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise IngestError(f"Invalid JSONL at record {count + 1}: {exc}") from exc
            if isinstance(record, dict):
                keys.update(record.keys())
            count += 1
    if count == 0:
        raise IngestError("JSONL file contains no records.")
    return Modality.text, count, {"kind": "jsonl", "fields": sorted(keys)}


def validate_zip_safety(zf: zipfile.ZipFile, archive_size: int) -> None:
    infos = zf.infolist()
    if len(infos) > MAX_ZIP_ENTRIES:
        raise IngestError(f"Archive has too many entries (> {MAX_ZIP_ENTRIES}).")
    total_uncompressed = 0
    for info in infos:
        name = PurePosixPath(info.filename.replace("\\", "/"))
        if name.is_absolute() or ".." in name.parts:
            raise IngestError(f"Archive contains an unsafe path: {info.filename!r}")
        total_uncompressed += info.file_size
    if total_uncompressed > MAX_UNCOMPRESSED_BYTES:
        raise IngestError("Archive expands beyond the 20 GB limit.")
    if archive_size > 0 and total_uncompressed / archive_size > MAX_COMPRESSION_RATIO:
        raise IngestError("Archive compression ratio exceeds safety limits.")


def _analyze_zip(path: Path) -> tuple[Modality, int, dict[str, Any]]:
    try:
        zf = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise IngestError("File is not a valid zip archive.") from exc
    with zf:
        validate_zip_safety(zf, path.stat().st_size)

        try:
            layout = layouts.read_layout(zf)
        except layouts.LayoutError as exc:
            raise IngestError(str(exc)) from exc
        if layout is not None:
            used = {item[key] for item in layout.items for key in ("image", "mask") if key in item}
            files = sum(not info.is_dir() for info in zf.infolist())
            return Modality.image, len(layout.items), layout.schema_info(files - len(used))

        # Folder-per-class convention: cats/img1.png → class "cats", counted
        # separately per media kind so the majority kind can be picked.
        by_kind: dict[Modality, dict[str, int]] = {}
        other_files = 0
        for info in zf.infolist():
            if info.is_dir():
                continue
            entry = PurePosixPath(info.filename.replace("\\", "/"))
            kind = _MEDIA_KINDS.get(entry.suffix.lower())
            if kind is not None:
                counts = by_kind.setdefault(kind, {})
                label = profilers.class_label(info.filename)
                counts[label] = counts.get(label, 0) + 1
            elif not entry.name.startswith("."):
                other_files += 1

        if not by_kind:
            raise IngestError("Archive contains no supported image, audio, or video files.")
        totals = {kind: sum(counts.values()) for kind, counts in by_kind.items()}
        # A tie goes to image, then audio, then video (max keeps the first).
        modality = max(
            (Modality.image, Modality.audio, Modality.video),
            key=lambda kind: totals.get(kind, 0),
        )
        class_counts = by_kind[modality]
        # Media of a minority kind isn't trained on (the trainer extracts
        # only the chosen kind), so it is reported alongside the rest.
        other_files += sum(n for kind, n in totals.items() if kind != modality)
        return (
            modality,
            totals[modality],
            {
                "kind": f"{modality.value}_folder",
                "classes": sorted(class_counts),
                "class_counts": class_counts,
                "other_files": other_files,
            },
        )
