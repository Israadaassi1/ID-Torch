import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from studio_api.models import DatasetSource, Modality, VersionStatus


class CreateDatasetRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    source: DatasetSource = DatasetSource.upload
    source_ref: str | None = Field(default=None, max_length=500)


class DatasetResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    modality: Modality | None
    source: DatasetSource
    source_ref: str | None
    created_at: datetime


class VersionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    dataset_id: uuid.UUID
    version: int
    status: VersionStatus
    size_bytes: int | None
    num_samples: int | None
    schema_info: dict[str, Any] | None
    splits: dict[str, Any] | None
    error: str | None
    created_at: datetime


class SplitSpec(BaseModel):
    fraction: float = Field(gt=0, lt=1)


class CreateSplitsRequest(BaseModel):
    """Deterministic fractional splits (FR-3.6). Fractions must sum to 1."""

    train: SplitSpec
    val: SplitSpec
    test: SplitSpec
    seed: int = 42
    strategy: Literal["hash_by_index", "stratified"] = "hash_by_index"
    """`hash_by_index` buckets each row by hashing its position, so it needs
    nothing but the row count. `stratified` preserves each class's
    proportions in every split, which needs the label values and so is only
    accepted for a version whose classes are known (R4.4, FR-3.6)."""


class AnalysisResponse(BaseModel):
    dataset_version_id: uuid.UUID
    summary: dict[str, Any]
    findings: list[dict[str, Any]]
    report_md: str | None
    viz_manifest: dict[str, Any] | None


class StartUploadRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=300)
    total_bytes: int = Field(gt=0)
    content_type: str = Field(default="application/octet-stream", max_length=120)


class StartUploadResponse(BaseModel):
    session_id: uuid.UUID
    part_size: int
    part_urls: list[str]


class CompletedPart(BaseModel):
    part_number: int = Field(ge=1)
    etag: str


class CompleteUploadRequest(BaseModel):
    parts: list[CompletedPart]


class PartUrl(BaseModel):
    part_number: int = Field(ge=1)
    url: str


class ResumeUploadResponse(BaseModel):
    """What a client needs to continue an interrupted upload (FR-3.1):
    the parts storage already has, plus freshly presigned URLs for the
    rest (the original URLs may have expired during the pause)."""

    session_id: uuid.UUID
    part_size: int
    total_bytes: int
    uploaded_parts: list[CompletedPart]
    part_urls: list[PartUrl]
