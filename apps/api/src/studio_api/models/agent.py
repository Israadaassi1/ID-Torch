import enum
import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, Enum, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from studio_api.db import Base
from studio_api.ids import uuid7
from studio_api.models.user import TimestampMixin


class MessageRole(enum.StrEnum):
    user = "user"
    assistant = "assistant"


class PlanStatus(enum.StrEnum):
    awaiting_approval = "awaiting_approval"
    executing = "executing"
    completed = "completed"
    failed = "failed"
    rejected = "rejected"


class StepStatus(enum.StrEnum):
    pending = "pending"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"
    skipped = "skipped"
    rejected = "rejected"


message_role_enum = Enum(
    MessageRole, name="message_role", values_callable=lambda e: [m.value for m in e]
)
plan_status_enum = Enum(
    PlanStatus, name="plan_status", values_callable=lambda e: [m.value for m in e]
)
step_status_enum = Enum(
    StepStatus, name="step_status", values_callable=lambda e: [m.value for m in e]
)


class Conversation(TimestampMixin, Base):
    __tablename__ = "conversations"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid7)
    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    title: Mapped[str] = mapped_column(String(200), default="New conversation")
    archived_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # FR-2.8: server-side compaction. The full message history is never
    # deleted (FR-2.1 still lists every message) — only what's actually SENT
    # to the model on the next turn is folded: everything up to and
    # including compacted_through_id collapses into this one summary. No FK:
    # messages are never deleted, and uuid7 ids are monotonic, so this is
    # just an opaque, always-valid cutoff marker for the id ordering
    # `_build_request_messages` already queries by.
    compacted_summary: Mapped[str | None] = mapped_column(Text)
    compacted_through_id: Mapped[uuid.UUID | None] = mapped_column()


class Message(TimestampMixin, Base):
    """Anthropic content-block arrays stored verbatim (FR-2.1, FR-2.8)."""

    __tablename__ = "messages"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid7)
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), index=True
    )
    role: Mapped[MessageRole] = mapped_column(message_role_enum)
    content: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)
    usage: Mapped[dict[str, Any] | None] = mapped_column(JSONB)


class Plan(TimestampMixin, Base):
    """The transparency gate (FR-2.3): mutating tool calls pause here."""

    __tablename__ = "plans"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid7)
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), index=True
    )
    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    title: Mapped[str] = mapped_column(String(200))
    status: Mapped[PlanStatus] = mapped_column(
        plan_status_enum, default=PlanStatus.awaiting_approval
    )
    auto_approved: Mapped[bool] = mapped_column(default=False)


class PlanStep(TimestampMixin, Base):
    __tablename__ = "plan_steps"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid7)
    plan_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("plans.id", ondelete="CASCADE"), index=True
    )
    ordinal: Mapped[int] = mapped_column(Integer)
    title: Mapped[str] = mapped_column(String(300))
    tool_name: Mapped[str] = mapped_column(String(64))
    tool_args: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    tool_use_id: Mapped[str] = mapped_column(String(64))  # anthropic block id
    mutating: Mapped[bool] = mapped_column(default=True)
    status: Mapped[StepStatus] = mapped_column(step_status_enum, default=StepStatus.pending)
    result_summary: Mapped[str | None] = mapped_column(Text)
    result_refs: Mapped[dict[str, Any] | None] = mapped_column(JSONB)  # entities touched (FR-2.6)
    error: Mapped[str | None] = mapped_column(Text)
