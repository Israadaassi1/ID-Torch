import enum
import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, Enum, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from studio_api.db import Base
from studio_api.ids import uuid7
from studio_api.models.user import TimestampMixin


class ModelTask(enum.StrEnum):
    image_classification = "image_classification"
    object_detection = "object_detection"
    segmentation = "segmentation"
    text_classification = "text_classification"
    seq2seq = "seq2seq"
    tabular_classification = "tabular_classification"
    tabular_regression = "tabular_regression"
    audio_classification = "audio_classification"
    custom = "custom"


class VersionAuthor(enum.StrEnum):
    user = "user"
    agent = "agent"


task_enum = Enum(ModelTask, name="model_task", values_callable=lambda e: [m.value for m in e])
author_enum = Enum(
    VersionAuthor, name="version_author", values_callable=lambda e: [m.value for m in e]
)


class MlModel(TimestampMixin, Base):
    __tablename__ = "ml_models"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid7)
    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(120))
    task: Mapped[ModelTask] = mapped_column(task_enum, default=ModelTask.custom)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ModelVersion(TimestampMixin, Base):
    """Append-only (FR-5.4): every edit — code, IR, or agent — is a new version."""

    __tablename__ = "model_versions"
    __table_args__ = (UniqueConstraint("ml_model_id", "version", name="uq_model_versions"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid7)
    ml_model_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("ml_models.id", ondelete="CASCADE"), index=True
    )
    version: Mapped[int] = mapped_column(Integer)
    # Canonical typed graph; null when the code is outside the IR (custom).
    ir: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    code_snapshot_key: Mapped[str] = mapped_column(String(600))  # content-addressed
    entrypoint: Mapped[str] = mapped_column(String(200), default="model.py:Model")
    shape_report: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    created_by: Mapped[VersionAuthor] = mapped_column(author_enum, default=VersionAuthor.user)
    parent_version: Mapped[int | None] = mapped_column(Integer)
