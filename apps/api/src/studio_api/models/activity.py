import enum
import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, Enum, ForeignKey, String, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from studio_api.db import Base
from studio_api.ids import uuid7


class ActorType(enum.StrEnum):
    user = "user"
    agent = "agent"
    system = "system"


actor_type_enum = Enum(
    ActorType, name="actor_type", values_callable=lambda e: [m.value for m in e]
)


class ActivityEvent(Base):
    """Append-only project activity feed (docs/04-data-model.md §2.7).

    No updated_at: rows are immutable. UUIDv7 ids double as the
    keyset-pagination cursor (time-ordered).
    """

    __tablename__ = "activity_events"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid7)
    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    actor_type: Mapped[ActorType] = mapped_column(actor_type_enum, default=ActorType.system)
    actor_id: Mapped[uuid.UUID | None] = mapped_column()
    event: Mapped[str] = mapped_column(String(64))
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
