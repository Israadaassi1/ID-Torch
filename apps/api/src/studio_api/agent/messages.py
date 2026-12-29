"""The one way the agent stores a message, so that a conversation always reads
back, by (created_at, id), in the order it was written.

Neither the clock nor the UUIDv7 id can be trusted for that on its own: a
corrected clock steps back, and ids made from it step back with it."""

import uuid
from datetime import timedelta
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.models import Conversation, Message, MessageRole


async def add_message(
    session: AsyncSession,
    conversation_id: uuid.UUID,
    role: MessageRole,
    content: list[dict[str, Any]],
    usage: dict[str, Any] | None = None,
) -> Message:
    """Adds a message stamped after every earlier one. The caller commits, and
    must do so straight away: until then other writers to the conversation wait."""
    await session.execute(
        select(Conversation.id)
        .where(Conversation.id == conversation_id)
        .with_for_update(key_share=True)  # NO KEY UPDATE: plans can still refer to it
    )
    # The database's clock: one for every API host and worker, and the one that
    # stamped the rows already there. greatest() skips the NULL of a first message.
    stamp = await session.scalar(
        select(
            func.greatest(
                func.clock_timestamp(),
                func.max(Message.created_at) + timedelta(microseconds=1),
            )
        ).where(Message.conversation_id == conversation_id)
    )
    message = Message(
        conversation_id=conversation_id,
        role=role,
        content=content,
        usage=usage,
        created_at=stamp,
    )
    session.add(message)
    return message
