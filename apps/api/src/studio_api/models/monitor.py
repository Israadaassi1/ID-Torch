import enum
import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, Enum, Float, ForeignKey, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from studio_api.db import Base
from studio_api.ids import uuid7
from studio_api.models.user import TimestampMixin


class DriftSeverity(enum.StrEnum):
    ok = "ok"
    warning = "warning"
    critical = "critical"


class AlertSeverity(enum.StrEnum):
    info = "info"
    warning = "warning"
    critical = "critical"


drift_severity_enum = Enum(
    DriftSeverity, name="drift_severity", values_callable=lambda e: [m.value for m in e]
)
alert_severity_enum = Enum(
    AlertSeverity, name="alert_severity", values_callable=lambda e: [m.value for m in e]
)


class PredictionLog(Base):
    """Sampled prediction record for monitoring (FR-14.2).

    Plain table at v1 scale (prod would offload to object storage per
    docs/04-data-model.md §4). Retained for drift analysis + audits."""

    __tablename__ = "prediction_logs"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid7)
    deployment_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("deployments.id", ondelete="CASCADE"), index=True
    )
    inputs: Mapped[list[Any]] = mapped_column(JSONB)  # feature vector(s)
    prediction: Mapped[dict[str, Any]] = mapped_column(JSONB)  # argmax/output
    latency_ms: Mapped[float] = mapped_column(Float)
    is_error: Mapped[bool] = mapped_column(default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )


class DriftReport(TimestampMixin, Base):
    """Scheduled/triggered drift analysis for a deployment (FR-14.3)."""

    __tablename__ = "drift_reports"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid7)
    deployment_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("deployments.id", ondelete="CASCADE"), index=True
    )
    job_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("jobs.id", ondelete="SET NULL"))
    window: Mapped[dict[str, Any]] = mapped_column(JSONB)  # {n_recent, n_baseline}
    input_drift: Mapped[dict[str, Any]] = mapped_column(JSONB)  # per-feature PSI
    prediction_drift: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    data_quality: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    severity: Mapped[DriftSeverity] = mapped_column(drift_severity_enum)
    narrative_md: Mapped[str | None] = mapped_column(Text)


class Alert(TimestampMixin, Base):
    """Actionable alert with an AI recommendation (FR-14.4)."""

    __tablename__ = "alerts"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid7)
    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    deployment_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("deployments.id", ondelete="CASCADE")
    )
    severity: Mapped[AlertSeverity] = mapped_column(alert_severity_enum)
    title: Mapped[str] = mapped_column(String(200))
    body_md: Mapped[str] = mapped_column(Text)
    ai_recommendation_md: Mapped[str | None] = mapped_column(Text)
    acknowledged_by: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL")
    )
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class EndpointMetricRollup(Base):
    """Coarse per-window serving metrics (FR-14.1). Raw scrape would live in
    Prometheus in prod; this is the queryable rollup for the console."""

    __tablename__ = "endpoint_metrics"

    deployment_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("deployments.id", ondelete="CASCADE"), primary_key=True
    )
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    requests: Mapped[int] = mapped_column(Integer, default=0)
    errors: Mapped[int] = mapped_column(Integer, default=0)
    p50_ms: Mapped[float] = mapped_column(Float, default=0.0)
    p95_ms: Mapped[float] = mapped_column(Float, default=0.0)
    p99_ms: Mapped[float] = mapped_column(Float, default=0.0)
