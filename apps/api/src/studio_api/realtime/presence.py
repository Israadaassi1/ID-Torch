"""Project presence (FR-16.6).

TTL-based liveness: a user is "present" in a project while their socket
keeps refreshing a Redis sorted-set entry (member = user id, score = expiry
epoch). This survives ungraceful disconnects and multiple tabs without any
per-connection cleanup — stale entries simply age out. Presence is display
sugar, so eventual (~TTL) accuracy is the right trade-off.
"""

import time
import uuid

import redis.asyncio as aioredis

PRESENCE_KEY = "presence:project:{project_id}"
PRESENCE_TTL_SECONDS = 30


def _key(project_id: uuid.UUID) -> str:
    return PRESENCE_KEY.format(project_id=project_id)


async def mark_present(
    redis: aioredis.Redis, project_id: uuid.UUID, user_id: uuid.UUID
) -> None:
    """Record/refresh a user's liveness in a project."""
    key = _key(project_id)
    await redis.zadd(key, {str(user_id): time.time() + PRESENCE_TTL_SECONDS})
    # Bound the key's lifetime if the project goes quiet entirely.
    await redis.expire(key, PRESENCE_TTL_SECONDS * 2)


async def active_user_ids(
    redis: aioredis.Redis, project_id: uuid.UUID
) -> list[uuid.UUID]:
    """Prune expired entries and return the currently-present user ids."""
    key = _key(project_id)
    await redis.zremrangebyscore(key, 0, time.time())
    # decode_responses=True → members come back as str (stub types it loosely).
    members = await redis.zrange(key, 0, -1)
    out: list[uuid.UUID] = []
    for m in members:
        try:
            out.append(uuid.UUID(str(m)))
        except ValueError:
            continue
    return out
