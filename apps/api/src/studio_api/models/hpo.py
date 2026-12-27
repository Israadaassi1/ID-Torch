import enum
import uuid
from typing import Any

from sqlalchemy import Enum, Float, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from studio_api.db import Base
from studio_api.ids import uuid7
from studio_api.models.user import TimestampMixin


class StudyStatus(enum.StrEnum):
    queued = "queued"
    running = "running"
    completed = "completed"
    failed = "failed"


class TrialState(enum.StrEnum):
    running = "running"
    complete = "complete"
    pruned = "pruned"
    failed = "failed"


study_status_enum = Enum(
    StudyStatus, name="hpo_study_status", values_callable=lambda e: [m.value for m in e]
)
trial_state_enum = Enum(
    TrialState, name="hpo_trial_state", values_callable=lambda e: [m.value for m in e]
)


class HpoStudy(TimestampMixin, Base):
    """A hyperparameter optimization study (FR-10)."""

    __tablename__ = "hpo_studies"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid7)
    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    dataset_version_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("dataset_versions.id", ondelete="CASCADE")
    )
    name: Mapped[str] = mapped_column(String(120))
    objective: Mapped[dict[str, Any]] = mapped_column(JSONB)  # {metric, direction}
    search_space: Mapped[dict[str, Any]] = mapped_column(JSONB)
    algorithm: Mapped[str] = mapped_column(String(16), default="tpe")
    max_trials: Mapped[int] = mapped_column(Integer, default=20)
    status: Mapped[StudyStatus] = mapped_column(study_status_enum, default=StudyStatus.queued)
    best_params: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    best_value: Mapped[float | None] = mapped_column(Float)
    summary_md: Mapped[str | None] = mapped_column(Text)
    job_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("jobs.id", ondelete="SET NULL"))
    label_column: Mapped[str] = mapped_column(String(120), default="label")
    # The model each trial trains; NULL tunes the built-in stand-in network.
    model_version_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("model_versions.id", ondelete="CASCADE")
    )


class HpoTrial(Base):
    __tablename__ = "hpo_trials"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid7)
    study_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("hpo_studies.id", ondelete="CASCADE"), index=True
    )
    number: Mapped[int] = mapped_column(Integer)
    params: Mapped[dict[str, Any]] = mapped_column(JSONB)
    value: Mapped[float | None] = mapped_column(Float)
    state: Mapped[TrialState] = mapped_column(trial_state_enum, default=TrialState.running)
    reason: Mapped[str | None] = mapped_column(String(500))  # why a trial failed
