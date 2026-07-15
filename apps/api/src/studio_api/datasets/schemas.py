import uuid
from datetime import datetime
from typing import Any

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
