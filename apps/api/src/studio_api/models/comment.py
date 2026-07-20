import enum
import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, Enum, ForeignKey, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from studio_api.db import Base
from studio_api.ids import uuid7
from studio_api.models.user import TimestampMixin


class CommentTarget(enum.StrEnum):
    run = "run"
    registry_version = "registry_version"
    dataset = "dataset"
    code_file = "code_file"


comment_target_enum = Enum(
    CommentTarget, name="comment_target", values_callable=lambda e: [m.value for m in e]
)


class Comment(TimestampMixin, Base):
    """Threaded, optionally line-anchored comments (FR-16.2)."""

    __tablename__ = "comments"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid7)
    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    author_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL")
    )
    target_type: Mapped[CommentTarget] = mapped_column(comment_target_enum)
    target_id: Mapped[uuid.UUID] = mapped_column(index=True)
    anchor: Mapped[dict[str, Any] | None] = mapped_column(JSONB)  # e.g. {file, line}
    body_md: Mapped[str] = mapped_column(Text)
    parent_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("comments.id", ondelete="CASCADE")
    )
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
