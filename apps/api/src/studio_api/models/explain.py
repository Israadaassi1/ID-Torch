import enum
import uuid
from typing import Any

from sqlalchemy import Enum, ForeignKey, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from studio_api.db import Base
from studio_api.ids import uuid7
from studio_api.models.user import TimestampMixin


class ExplanationStatus(enum.StrEnum):
    running = "running"
    ready = "ready"
    failed = "failed"


explanation_status_enum = Enum(
    ExplanationStatus, name="explanation_status", values_callable=lambda e: [m.value for m in e]
)


class Explanation(TimestampMixin, Base):
    """An explainability result for a registered model version (FR-11).

    v1 method: permutation feature importance (tabular). Grad-CAM / SHAP
    slot in behind the same {method, result} shape."""

    __tablename__ = "explanations"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid7)
    registry_version_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("registry_versions.id", ondelete="CASCADE"), index=True
    )
    method: Mapped[str] = mapped_column(String(48))  # "permutation_importance"
    status: Mapped[ExplanationStatus] = mapped_column(
        explanation_status_enum, default=ExplanationStatus.running
    )
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    error: Mapped[str | None] = mapped_column(Text)
    job_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("jobs.id", ondelete="SET NULL"))
