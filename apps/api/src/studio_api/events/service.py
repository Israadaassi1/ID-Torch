"""Domain event bus (docs/02-architecture.md §5).

emit() does two things:
  1. optionally persists an ActivityEvent row (the project activity feed)
  2. publishes an envelope to Redis pub/sub, which the WS gateway fans
     out to subscribed browsers

Publishing is fire-and-forget: a Redis hiccup must never fail the
business action that triggered the event.
"""

import json
import logging
import uuid
from datetime import UTC, datetime
from typing import Any

import redis.asyncio as aioredis
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.models import ActivityEvent, ActorType
from studio_api.settings import get_settings

logger = logging.getLogger("studio.events")


def project_channel(project_id: uuid.UUID) -> str:
    return f"project:{project_id}"


async def publish(channel: str, event: str, data: dict[str, Any]) -> None:
    envelope = json.dumps(
        {
            "channel": channel,
            "event": event,
            "data": data,
            "ts": datetime.now(UTC).isoformat(),
        },
        default=str,
    )
    try:
        client = aioredis.from_url(get_settings().redis_url)
        try:
            await client.publish(channel, envelope)
        finally:
            await client.aclose()
    except Exception:  # noqa: BLE001 — realtime is best-effort by design
        logger.warning(
            "event publish failed",
            extra={"extra_fields": {"channel": channel, "event": event}},
        )


async def emit(
    session: AsyncSession | None,
    *,
    event: str,
    project_id: uuid.UUID,
    payload: dict[str, Any] | None = None,
    actor_type: ActorType = ActorType.system,
    actor_id: uuid.UUID | None = None,
    record_activity: bool = True,
) -> None:
    """Emit a domain event. `session` is required when record_activity=True."""
    payload = payload or {}
    if record_activity:
        assert session is not None, "emit(record_activity=True) needs a session"
        session.add(
            ActivityEvent(
                project_id=project_id,
                actor_type=actor_type,
                actor_id=actor_id,
                event=event,
                payload=payload,
            )
        )
        await session.commit()
    await publish(project_channel(project_id), event, payload)
