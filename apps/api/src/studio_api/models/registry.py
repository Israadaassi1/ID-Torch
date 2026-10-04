import enum
import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import BigInteger, DateTime, Enum, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from studio_api.db import Base
from studio_api.ids import uuid7
from studio_api.models.user import TimestampMixin


class Stage(enum.StrEnum):
    none = "none"
    staging = "staging"
    production = "production"
    archived = "archived"


stage_enum = Enum(Stage, name="registry_stage", values_callable=lambda e: [m.value for m in e])


class RegistryModel(TimestampMixin, Base):
    """A named, managed model asset (FR-12)."""

    __tablename__ = "registry_models"
    __table_args__ = (
        UniqueConstraint("project_id", "name", name="uq_registry_models_project_name"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid7)
    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(120))
    description: Mapped[str | None] = mapped_column(String(2000))
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class RegistryVersion(TimestampMixin, Base):
    """Immutable once created (FR-12.4)."""

    __tablename__ = "registry_versions"
    __table_args__ = (
        UniqueConstraint("registry_model_id", "version", name="uq_registry_versions"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid7)
    registry_model_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("registry_models.id", ondelete="CASCADE"), index=True
    )
    version: Mapped[int] = mapped_column(Integer)
    run_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("runs.id", ondelete="SET NULL"))
    model_version_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("model_versions.id", ondelete="SET NULL")
    )
    dataset_version_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("dataset_versions.id", ondelete="SET NULL")
    )
    checkpoint_key: Mapped[str | None] = mapped_column(String(600))
    signature: Mapped[dict[str, Any] | None] = mapped_column(JSONB)  # input/output spec
    metrics: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    size_bytes: Mapped[int | None] = mapped_column(BigInteger)
    stage: Mapped[Stage] = mapped_column(stage_enum, default=Stage.none)
    stage_changed_by: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL")
    )
    stage_changed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # R7.5: a non-admin's request to promote to production, when the project
    # requires one (Project.settings.require_prod_approval). Cleared on any
    # stage change — approving IS just an admin calling set_stage, rejecting
    # clears this without one.
    promotion_requested_by: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL")
    )
    promotion_requested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
