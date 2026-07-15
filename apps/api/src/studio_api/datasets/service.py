"""Dataset + upload-session flows (FR-3.1, FR-3.7)."""

import math
import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.errors import ApiError
from studio_api.events.service import emit
from studio_api.jobs.service import enqueue_job
from studio_api.models import (
    ActorType,
    Dataset,
    DatasetAnalysis,
    DatasetSource,
    DatasetVersion,
    UploadSession,
    UploadStatus,
    VersionStatus,
)
from studio_api.storage import service as storage

MAX_DATASET_BYTES = 10 * 1024**3  # 10 GB (FR-3.1)
PART_SIZE = 16 * 1024**2  # 16 MiB parts
UPLOAD_SESSION_TTL_HOURS = 24

ALLOWED_EXTENSIONS = {
    ".csv", ".json", ".jsonl", ".zip", ".txt", ".md",
    ".wav", ".mp3", ".flac", ".mp4",
    ".png", ".jpg", ".jpeg", ".webp",
}


def _now() -> datetime:
    return datetime.now(UTC)


def _safe_filename(filename: str) -> str:
    name = filename.replace("\\", "/").split("/")[-1].strip()
    if not name or name.startswith("."):
        raise ApiError("validation.failed", "Invalid filename.", 422)
    suffix = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if suffix not in ALLOWED_EXTENSIONS:
        raise ApiError(
            "validation.failed",
            f"Unsupported file type {suffix or '(none)'}.",
            422,
            {"allowed": sorted(ALLOWED_EXTENSIONS)},
        )
    return name


async def create_dataset(
    session: AsyncSession,
    project_id: uuid.UUID,
    actor_id: uuid.UUID,
    name: str,
    source: DatasetSource,
    source_ref: str | None,
) -> Dataset:
    if source != DatasetSource.upload:
        # URL / HF / torchvision sources arrive in a later work package (FR-3.2).
        raise ApiError("validation.failed", "Only 'upload' datasets are supported yet.", 422)
    dataset = Dataset(
        project_id=project_id, name=name.strip(), source=source, source_ref=source_ref
    )
    session.add(dataset)
    await session.commit()
    await session.refresh(dataset)
    await emit(
        session,
        event="dataset.created",
        project_id=project_id,
        payload={"dataset_id": str(dataset.id), "name": dataset.name},
        actor_type=ActorType.user,
        actor_id=actor_id,
    )
    return dataset


async def list_datasets(session: AsyncSession, project_id: uuid.UUID) -> list[Dataset]:
    rows = await session.scalars(
        select(Dataset)
        .where(Dataset.project_id == project_id, Dataset.deleted_at.is_(None))
        .order_by(Dataset.created_at.desc())
    )
    return list(rows.all())


async def list_versions(session: AsyncSession, dataset_id: uuid.UUID) -> list[DatasetVersion]:
    rows = await session.scalars(
        select(DatasetVersion)
        .where(DatasetVersion.dataset_id == dataset_id)
        .order_by(DatasetVersion.version.desc())
    )
    return list(rows.all())


async def start_upload_session(
    session: AsyncSession,
    dataset: Dataset,
    user_id: uuid.UUID,
    filename: str,
    total_bytes: int,
    content_type: str,
) -> tuple[UploadSession, list[str]]:
    if total_bytes <= 0 or total_bytes > MAX_DATASET_BYTES:
        raise ApiError(
            "validation.failed",
            "File size must be between 1 byte and 10 GB.",
            422,
            {"max_bytes": MAX_DATASET_BYTES},
        )
    name = _safe_filename(filename)
    next_version = await _next_version_number(session, dataset.id)
    object_key = f"{dataset.project_id}/{dataset.id}/v{next_version}/{name}"

    upload_id = storage.create_multipart_upload("datasets", object_key, content_type)
    part_count = max(1, math.ceil(total_bytes / PART_SIZE))
    part_urls = [
        storage.presign_upload_part("datasets", object_key, upload_id, n)
        for n in range(1, part_count + 1)
    ]

    upload = UploadSession(
        dataset_id=dataset.id,
        user_id=user_id,
        filename=name,
        content_type=content_type,
        total_bytes=total_bytes,
        part_size=PART_SIZE,
        object_key=object_key,
        multipart_upload_id=upload_id,
        expires_at=_now() + timedelta(hours=UPLOAD_SESSION_TTL_HOURS),
    )
    session.add(upload)
    await session.commit()
    await session.refresh(upload)
    return upload, part_urls


async def _next_version_number(session: AsyncSession, dataset_id: uuid.UUID) -> int:
    current = await session.scalar(
        select(func.max(DatasetVersion.version)).where(DatasetVersion.dataset_id == dataset_id)
    )
    return (current or 0) + 1


async def create_splits(
    session: AsyncSession,
    version: DatasetVersion,
    project_id: uuid.UUID,
    actor_id: uuid.UUID,
    fractions: dict[str, float],
    seed: int,
) -> DatasetVersion:
    """Versions are immutable — a split spec creates a new version over the
    same stored data (FR-3.6, FR-3.7)."""
    if version.status != VersionStatus.ready:
        raise ApiError("resource.conflict", "Splits require a ready version.", 409)
    total = sum(fractions.values())
    if abs(total - 1.0) > 1e-6:
        raise ApiError(
            "validation.failed",
            f"Split fractions must sum to 1.0 (got {total:.4f}).",
            422,
        )

    new_version = DatasetVersion(
        dataset_id=version.dataset_id,
        version=await _next_version_number(session, version.dataset_id),
        storage_prefix=version.storage_prefix,  # same data, new metadata
        size_bytes=version.size_bytes,
        num_samples=version.num_samples,
        schema_info=version.schema_info,
        splits={"seed": seed, "fractions": fractions, "strategy": "hash_by_index"},
        status=VersionStatus.ready,
    )
    session.add(new_version)
    await session.flush()

    # The underlying data is identical — carry the analysis forward.
    source_analysis = await session.scalar(
        select(DatasetAnalysis).where(DatasetAnalysis.dataset_version_id == version.id)
    )
    if source_analysis is not None:
        session.add(
            DatasetAnalysis(
                dataset_version_id=new_version.id,
                summary=source_analysis.summary,
                findings=source_analysis.findings,
                report_md=source_analysis.report_md,
                viz_manifest=source_analysis.viz_manifest,
            )
        )
    await session.commit()
    await session.refresh(new_version)

    await emit(
        session,
        event="dataset.version_created",
        project_id=project_id,
        payload={
            "dataset_id": str(version.dataset_id),
            "dataset_version_id": str(new_version.id),
            "version": new_version.version,
            "splits": True,
        },
        actor_type=ActorType.user,
        actor_id=actor_id,
    )
    return new_version


async def complete_upload(
    session: AsyncSession,
    upload: UploadSession,
    parts: list[tuple[int, str]],
    project_id: uuid.UUID,
    actor_id: uuid.UUID,
) -> DatasetVersion:
    if upload.status != UploadStatus.pending:
        raise ApiError("resource.conflict", f"Upload session already {upload.status.value}.", 409)
    if upload.expires_at <= _now():
        raise ApiError("auth.token_expired", "Upload session has expired.", 401)
    if not parts:
        raise ApiError("validation.failed", "At least one uploaded part is required.", 422)

    await storage.complete_multipart_upload(
        "datasets", upload.object_key, upload.multipart_upload_id, parts
    )
    stat = await storage.stat_object("datasets", upload.object_key)
    if stat is None:
        raise ApiError("sandbox.failed", "Upload completed but the object is missing.", 502)

    version = DatasetVersion(
        dataset_id=upload.dataset_id,
        version=await _next_version_number(session, upload.dataset_id),
        storage_prefix="/".join(upload.object_key.split("/")[:-1]),
        size_bytes=stat.size_bytes,
        status=VersionStatus.processing,
    )
    upload.status = UploadStatus.completed
    session.add_all([version, upload])
    await session.commit()
    await session.refresh(version)

    await emit(
        session,
        event="dataset.version_created",
        project_id=project_id,
        payload={
            "dataset_id": str(upload.dataset_id),
            "dataset_version_id": str(version.id),
            "version": version.version,
        },
        actor_type=ActorType.user,
        actor_id=actor_id,
    )
    await enqueue_job(
        session,
        "analysis.dataset_ingest",
        {"dataset_version_id": str(version.id), "object_key": upload.object_key},
        project_id=project_id,
        created_by=actor_id,
    )
    # Reflect any state the ingest job already wrote (it completes inline in
    # eager mode; in production this still reads back "processing").
    await session.refresh(version)
    return version
