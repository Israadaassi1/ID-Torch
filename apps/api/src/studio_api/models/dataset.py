import enum
import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    DateTime,
    Enum,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from studio_api.db import Base
from studio_api.ids import uuid7
from studio_api.models.user import TimestampMixin


class Modality(enum.StrEnum):
    image = "image"
    tabular = "tabular"
    text = "text"
    audio = "audio"
    video = "video"
    mixed = "mixed"


class DatasetSource(enum.StrEnum):
    upload = "upload"
    url = "url"
    huggingface = "huggingface"
    torchvision = "torchvision"


class VersionStatus(enum.StrEnum):
    uploading = "uploading"
    processing = "processing"
    ready = "ready"
    failed = "failed"


class UploadStatus(enum.StrEnum):
    pending = "pending"
    completed = "completed"
    aborted = "aborted"


modality_enum = Enum(
    Modality, name="dataset_modality", values_callable=lambda e: [m.value for m in e]
)
source_enum = Enum(
    DatasetSource, name="dataset_source", values_callable=lambda e: [m.value for m in e]
)
version_status_enum = Enum(
    VersionStatus, name="dataset_version_status", values_callable=lambda e: [m.value for m in e]
)
upload_status_enum = Enum(
    UploadStatus, name="upload_session_status", values_callable=lambda e: [m.value for m in e]
)


class Dataset(TimestampMixin, Base):
    __tablename__ = "datasets"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid7)
    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(120))
    # Detected on ingest for uploads; may be null until the first version is ready.
    modality: Mapped[Modality | None] = mapped_column(modality_enum)
    source: Mapped[DatasetSource] = mapped_column(source_enum, default=DatasetSource.upload)
    source_ref: Mapped[str | None] = mapped_column(String(500))
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class DatasetVersion(TimestampMixin, Base):
    """Immutable once ready (FR-3.7)."""

    __tablename__ = "dataset_versions"
    __table_args__ = (UniqueConstraint("dataset_id", "version", name="uq_dataset_versions"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid7)
    dataset_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), index=True
    )
    version: Mapped[int] = mapped_column(Integer)
    storage_prefix: Mapped[str] = mapped_column(String(500))  # datasets bucket prefix
    size_bytes: Mapped[int | None] = mapped_column(BigInteger)
    num_samples: Mapped[int | None] = mapped_column(BigInteger)
    schema_info: Mapped[dict[str, Any] | None] = mapped_column("schema", JSONB)
    splits: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    status: Mapped[VersionStatus] = mapped_column(
        version_status_enum, default=VersionStatus.uploading
    )
    error: Mapped[str | None] = mapped_column(Text)


class DatasetAnalysis(TimestampMixin, Base):
    """Profiling output for one dataset version (FR-3.3/3.4).

    findings: [{kind, severity: info|warning|critical, message, evidence}]
    report_md arrives with the AI dataset report (work package 2.5);
    viz_manifest with visualization precompute (2.4).
    """

    __tablename__ = "dataset_analyses"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid7)
    dataset_version_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("dataset_versions.id", ondelete="CASCADE"), unique=True
    )
    job_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("jobs.id", ondelete="SET NULL"))
    summary: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    findings: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, default=list)
    report_md: Mapped[str | None] = mapped_column(Text)
    viz_manifest: Mapped[dict[str, Any] | None] = mapped_column(JSONB)


class UploadSession(TimestampMixin, Base):
    """One S3 multipart upload (resumable chunked uploads, FR-3.1)."""

    __tablename__ = "upload_sessions"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid7)
    dataset_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), index=True
    )
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    filename: Mapped[str] = mapped_column(String(300))
    content_type: Mapped[str] = mapped_column(String(120))
    total_bytes: Mapped[int] = mapped_column(BigInteger)
    part_size: Mapped[int] = mapped_column(Integer)
    object_key: Mapped[str] = mapped_column(String(600))
    multipart_upload_id: Mapped[str] = mapped_column(String(200))
    status: Mapped[UploadStatus] = mapped_column(upload_status_enum, default=UploadStatus.pending)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
