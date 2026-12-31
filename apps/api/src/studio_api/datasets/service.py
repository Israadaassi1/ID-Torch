"""Dataset + upload-session flows (FR-3.1, FR-3.7)."""

import math
import uuid
from datetime import UTC, datetime, timedelta

from botocore.exceptions import ClientError
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api import quotas
from studio_api.datasets import media
from studio_api.datasets.profilers import IMAGE_EXTENSIONS
from studio_api.datasets.splits import (
    STRATEGIES,
    STRATEGY_HASH,
    STRATEGY_STRATIFIED,
)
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

# Derived from the sets ingest dispatches on, so an upload this accepts is one
# ingest can read. (They had drifted: .wav/.mp3/.flac/.mp4 and single images
# were accepted here and then failed ingest as "Unsupported dataset file type".)
ALLOWED_EXTENSIONS = {
    ".csv", ".json", ".jsonl", ".zip", ".txt", ".md",
    *IMAGE_EXTENSIONS, *media.AUDIO_EXTENSIONS, *media.VIDEO_EXTENSIONS,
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


#: (R4.1, FR-3.2) a public URL or a torchvision built-in kick off their
#: first version's fetch immediately — there is no separate "upload
#: session" step for them the way there is for `upload`. Hugging Face
#: dataset ids are deliberately not supported; see datasets/fetch.py's
#: module docstring for why.
AUTO_FETCH_SOURCES = (DatasetSource.url, DatasetSource.torchvision)


async def create_dataset(
    session: AsyncSession,
    project_id: uuid.UUID,
    actor_id: uuid.UUID,
    name: str,
    source: DatasetSource,
    source_ref: str | None,
) -> Dataset:
    if source == DatasetSource.huggingface:
        raise ApiError(
            "validation.failed",
            "Hugging Face dataset ids aren't supported — use the direct file URL "
            "(https://huggingface.co/datasets/<id>/resolve/main/<path>) with the 'url' source.",
            422,
        )
    if source in AUTO_FETCH_SOURCES and not (source_ref or "").strip():
        raise ApiError("validation.failed", f"{source.value} datasets need a source_ref.", 422)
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
    if source in AUTO_FETCH_SOURCES:
        assert source_ref is not None
        await _start_fetch(session, dataset, source, source_ref)
    return dataset


async def _start_fetch(
    session: AsyncSession, dataset: Dataset, source: DatasetSource, source_ref: str
) -> DatasetVersion:
    """Creates version 1 in-flight and enqueues the job that actually
    fetches it (datasets/fetch.py) — mirrors `complete_upload`'s own
    version lifecycle, just with the bytes arriving from a job instead of
    a browser multipart upload."""
    version = DatasetVersion(
        dataset_id=dataset.id,
        version=1,
        storage_prefix=f"{dataset.project_id}/{dataset.id}/v1",
        status=VersionStatus.uploading,
    )
    session.add(version)
    await session.commit()
    await session.refresh(version)
    job_kind = {
        DatasetSource.url: "analysis.dataset_fetch_url",
        DatasetSource.torchvision: "analysis.dataset_fetch_torchvision",
    }[source]
    await enqueue_job(
        session, job_kind,
        {"dataset_version_id": str(version.id), "source_ref": source_ref},
        project_id=dataset.project_id,
    )
    return version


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
    # A directory of its own: training reads whatever is under the version's
    # prefix, and the version number isn't known until the upload completes.
    object_key = f"{dataset.project_id}/{dataset.id}/{uuid.uuid4().hex}/{name}"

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


async def resume_upload_session(
    upload: UploadSession,
) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    """Re-presigns URLs for whatever parts S3 doesn't have yet, so a client
    that lost its in-memory progress (page reload, crash, a long pause past
    the original URLs' TTL) can continue an interrupted upload instead of
    restarting it from byte zero (FR-3.1). Returns (uploaded, remaining),
    where `remaining` pairs each missing part number with a fresh URL."""
    if upload.status != UploadStatus.pending:
        raise ApiError(
            "resource.conflict", f"Upload session already {upload.status.value}.", 409
        )
    if upload.expires_at <= _now():
        raise ApiError("auth.token_expired", "Upload session has expired.", 401)

    uploaded = sorted(
        await storage.list_uploaded_parts(
            "datasets", upload.object_key, upload.multipart_upload_id
        )
    )
    uploaded_numbers = {n for n, _ in uploaded}
    part_count = max(1, math.ceil(upload.total_bytes / upload.part_size))
    remaining_numbers = [n for n in range(1, part_count + 1) if n not in uploaded_numbers]
    remaining = [
        (
            n,
            storage.presign_upload_part(
                "datasets", upload.object_key, upload.multipart_upload_id, n
            ),
        )
        for n in remaining_numbers
    ]
    return uploaded, remaining


async def _next_version_number(session: AsyncSession, dataset_id: uuid.UUID) -> int:
    """Holds a lock on the dataset until the caller commits the new version, so
    two requests at once can't be given the same number."""
    await session.execute(
        select(Dataset.id).where(Dataset.id == dataset_id).with_for_update(key_share=True)
    )
    current = await session.scalar(
        select(func.max(DatasetVersion.version)).where(DatasetVersion.dataset_id == dataset_id)
    )
    return (current or 0) + 1


async def _stratification_label(session: AsyncSession, version: DatasetVersion) -> str:
    """The column a stratified split balances on, or a 422 explaining why
    this version cannot be stratified.

    Checked here, against statistics already computed at ingest, so the
    request path still reads no dataset file. The gate is "do we know this
    version's classes", which is also exactly the right question: a
    continuous target has no classes to balance (every value would be its
    own class of size one, so every row would land in the same split and the
    user would get a silently *unstratified* split instead of an error).
    """
    analysis = await session.scalar(
        select(DatasetAnalysis).where(DatasetAnalysis.dataset_version_id == version.id)
    )
    summary = (analysis.summary if analysis is not None else None) or {}
    schema_info = version.schema_info or {}

    # Tabular: the profiler records class_counts only when the label column
    # has at most 100 distinct values, which is the cardinality gate too.
    if summary.get("class_counts") and summary.get("label_column"):
        return str(summary["label_column"])
    # Image: folder-per-class, so the class list lives in schema_info.
    if schema_info.get("class_counts"):
        return "class"

    raise ApiError(
        "validation.failed",
        "This version cannot be stratified: no class statistics were recorded for it. "
        "Stratified splits need a label column with a known, bounded set of classes — "
        "a continuous target has none to balance. Use the hash_by_index strategy instead.",
        422,
    )


async def chart_object_key(
    session: AsyncSession, version: DatasetVersion, chart_key: str
) -> str:
    """Where in the viz bucket a version's chart payload is (FR-4.2).

    Ingest writes charts under the version it profiled. A split version (or a
    split of one) copies the manifest but not the objects, so they are found on
    the earlier version of the same data. Size and row count are matched as well
    as the prefix, because two uploads opened at once can share a prefix."""
    analysis = await session.scalar(
        select(DatasetAnalysis).where(DatasetAnalysis.dataset_version_id == version.id)
    )
    manifest = (analysis.viz_manifest if analysis is not None else None) or {}
    if chart_key not in [chart["key"] for chart in manifest.get("charts", [])]:
        raise ApiError("resource.not_found", "Chart not found.", 404)
    owners = await session.scalars(
        select(DatasetVersion.id)
        .where(
            DatasetVersion.dataset_id == version.dataset_id,
            DatasetVersion.storage_prefix == version.storage_prefix,
            DatasetVersion.size_bytes == version.size_bytes,
            DatasetVersion.num_samples == version.num_samples,
            DatasetVersion.version <= version.version,
        )
        .order_by(DatasetVersion.version.desc())
    )
    for owner_id in owners.all():
        key = f"{owner_id}/{chart_key}.json"
        if await storage.stat_object("viz", key) is not None:
            return key
    raise ApiError("resource.not_found", "Chart not found.", 404)


async def create_splits(
    session: AsyncSession,
    version: DatasetVersion,
    project_id: uuid.UUID,
    actor_id: uuid.UUID,
    fractions: dict[str, float],
    seed: int,
    strategy: str = STRATEGY_HASH,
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
    if strategy not in STRATEGIES:
        raise ApiError("validation.failed", f"Unknown split strategy {strategy!r}.", 422)
    label_column = None
    if strategy == STRATEGY_STRATIFIED:
        label_column = await _stratification_label(session, version)

    new_version = DatasetVersion(
        dataset_id=version.dataset_id,
        version=await _next_version_number(session, version.dataset_id),
        storage_prefix=version.storage_prefix,  # same data, new metadata
        size_bytes=version.size_bytes,
        num_samples=version.num_samples,
        schema_info=version.schema_info,
        splits={
            "seed": seed,
            "fractions": fractions,
            "strategy": strategy,
            # Recorded even though the trainer reads its own labels: it is
            # what tells a reader *which* column a stratified split was
            # balanced on, and the splits metadata is the only durable
            # record of that choice.
            "label_column": label_column,
        },
        status=VersionStatus.ready,
    )
    session.add(new_version)
    await session.flush()

    # The underlying data is identical — carry the analysis forward.
    # Re-read even if this session already holds the row: the report may have
    # landed while `_next_version_number` waited for the dataset lock.
    source_analysis = await session.scalar(
        select(DatasetAnalysis)
        .where(DatasetAnalysis.dataset_version_id == version.id)
        .execution_options(populate_existing=True)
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

    # Cross-split leakage (R4.4, FR-3.4): queued rather than computed here,
    # because answering it means reading the dataset file — see
    # datasets/leakage.py. The version is returned ready either way; the
    # finding lands on its analysis when the job completes.
    await enqueue_job(
        session,
        "analysis.split_leakage",
        {"dataset_version_id": str(new_version.id)},
        project_id=project_id,
    )
    return new_version


async def complete_upload(
    session: AsyncSession,
    upload: UploadSession,
    parts: list[tuple[int, str]],
    project_id: uuid.UUID,
    actor_id: uuid.UUID,
) -> DatasetVersion:
    # Locked until the commit below: a second completion of the same session
    # waits here, then sees it is already completed.
    await session.refresh(upload, with_for_update=True)
    if upload.status != UploadStatus.pending:
        raise ApiError("resource.conflict", f"Upload session already {upload.status.value}.", 409)
    if upload.expires_at <= _now():
        raise ApiError("auth.token_expired", "Upload session has expired.", 401)
    if not parts:
        raise ApiError("validation.failed", "At least one uploaded part is required.", 422)
    # Storage accepts a repeated number and stores that part twice.
    numbers = [number for number, _ in parts]
    if len(set(numbers)) != len(numbers) or not all(1 <= n <= 10_000 for n in numbers):
        raise ApiError(
            "validation.failed", "Part numbers must be unique and between 1 and 10000.", 422
        )

    try:
        await storage.complete_multipart_upload(
            "datasets", upload.object_key, upload.multipart_upload_id, parts
        )
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code")
        if code in ("InvalidPart", "InvalidPartOrder", "EntityTooSmall"):
            # Nothing was changed: the session stays pending for another try.
            raise ApiError(
                "validation.failed",
                f"Storage rejected the list of uploaded parts ({code}).",
                422,
            ) from exc
        if code == "NoSuchUpload":
            raise ApiError(
                "resource.conflict", "Storage no longer has this upload. Start a new one.", 409
            ) from exc
        raise
    stat = await storage.stat_object("datasets", upload.object_key)
    if stat is None:
        raise ApiError("sandbox.failed", "Upload completed but the object is missing.", 502)

    try:
        await quotas.check_storage_quota(session, project_id, additional_bytes=stat.size_bytes)
    except ApiError:
        # The bytes are already in the bucket (multipart completion can't be
        # gated before the fact) — don't leave a quota-rejected upload
        # occupying the storage it was just refused for.
        await storage.delete_object("datasets", upload.object_key)
        # S3 can't complete this upload a second time.
        upload.status = UploadStatus.aborted
        await session.commit()
        raise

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
