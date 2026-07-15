"""Dataset ingest job (analysis queue): schema inference + modality detection.

FR-3.3 (partial: schema/dtypes/counts — deep profiling is work package 2.3)
and the zip-safety checks from docs/08-security.md §4 (path traversal,
entry-count and expansion-ratio bombs).
"""

import tempfile
import uuid
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

from sqlalchemy import update
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from studio_api.agent import llm_client
from studio_api.datasets import profilers
from studio_api.events.service import emit
from studio_api.jobs.runtime import JobContext, job_handler
from studio_api.jobs.service import enqueue_job
from studio_api.models import Dataset, DatasetAnalysis, DatasetVersion, Modality, VersionStatus
from studio_api.settings import get_settings
from studio_api.storage import service as storage

MAX_ZIP_ENTRIES = 50_000
MAX_UNCOMPRESSED_BYTES = 20 * 1024**3
MAX_COMPRESSION_RATIO = 200  # zip-bomb heuristic

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac"}
TEXT_EXTENSIONS = {".txt", ".md"}


class IngestError(Exception):
    """User-visible ingest failure (bad file, unsafe archive, ...)."""


def _sessions() -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(get_settings().database_url, poolclass=NullPool)
    return engine, async_sessionmaker(engine, expire_on_commit=False)


@job_handler("analysis.dataset_ingest")
async def ingest_dataset(ctx: JobContext) -> None:
    version_id = uuid.UUID(str(ctx.args["dataset_version_id"]))
    object_key = str(ctx.args["object_key"])
    engine, sessions = _sessions()
    try:
        await ctx.report_progress(0.1)
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / Path(object_key).name
            await storage.download_to("datasets", object_key, str(local))
            await ctx.report_progress(0.5)

            try:
                modality, num_samples, schema_info = analyze_file(local)
            except IngestError as exc:
                await _mark(sessions, version_id, VersionStatus.failed, error=str(exc))
                await _emit_status(sessions, ctx, version_id, "failed")
                raise  # job is failed too; the error is user-visible on both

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

        # Chart payloads to object storage (FR-4.2: browsers get precomputed
        # summaries, never raw data). Best-effort like profiling.
        viz_manifest: dict[str, Any] | None = None
        try:
            manifest_charts = []
            for chart in charts:
                key = f"{version_id}/{chart['key']}.json"
                await storage.put_json("viz", key, chart)
                manifest_charts.append(
                    {"key": chart["key"], "type": chart["type"], "title": chart["title"]}
                )
            if manifest_charts:
                viz_manifest = {"charts": manifest_charts}
        except Exception:  # noqa: BLE001
            viz_manifest = None

        await ctx.report_progress(0.9)
        async with sessions() as session:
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
                update(Dataset).where(Dataset.id == version.dataset_id).values(modality=modality)
            )
            await session.commit()
        await _emit_status(sessions, ctx, version_id, "ready", findings=len(findings))

        # Chain the AI report when a provider key is configured (FR-3.5).
        # Without one the platform degrades gracefully — data still works.
        if llm_client.is_configured():
            async with sessions() as session:
                await enqueue_job(
                    session,
                    "analysis.dataset_report",
                    {"dataset_version_id": str(version_id)},
                    project_id=ctx.project_id,
                )
    finally:
        await engine.dispose()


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
    if modality == Modality.image:
        summary, findings, charts = profilers.profile_image_zip(path)
        class_counts = schema_info.get("class_counts") or {}
        findings.extend(profilers.image_class_findings(class_counts))
        if class_counts:
            charts.append(profilers.class_distribution_chart(class_counts))
        return summary, findings, charts
    if modality == Modality.text:
        return profilers.profile_text_lines(path)
    return {}, [], []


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
    raise IngestError(f"Unsupported dataset file type: {suffix}")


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

        class_counts: dict[str, int] = {}
        image_count = 0
        other_files = 0
        for info in zf.infolist():
            if info.is_dir():
                continue
            entry = PurePosixPath(info.filename.replace("\\", "/"))
            if entry.suffix.lower() in IMAGE_EXTENSIONS:
                image_count += 1
                # Folder-per-class convention: cats/img1.png → class "cats".
                label = entry.parts[-2] if len(entry.parts) >= 2 else "(root)"
                class_counts[label] = class_counts.get(label, 0) + 1
            elif not entry.name.startswith("."):
                other_files += 1

        if image_count == 0:
            raise IngestError("Archive contains no supported image files.")
        return (
            Modality.image,
            image_count,
            {
                "kind": "image_folder",
                "classes": sorted(class_counts),
                "class_counts": class_counts,
                "other_files": other_files,
            },
        )
