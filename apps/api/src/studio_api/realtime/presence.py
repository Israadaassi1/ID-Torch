"""Project presence (FR-16.6).

TTL-based liveness: a user is "present" in a project while their socket
keeps refreshing a Redis sorted-set entry (member = user id, score = expiry
epoch). This survives ungraceful disconnects and multiple tabs without any
per-connection cleanup — stale entries simply age out. Presence is display
sugar, so eventual (~TTL) accuracy is the right trade-off.

"Viewing what": a parallel hash (user id -> section string, e.g. "models")
records the last section each present user reported. It has no TTL of its
own — active_presence() below only ever reads it for ids the sorted set
still considers live, so a section left behind by a since-expired user is
simply never read, not a leak that needs its own expiry logic beyond the
same coarse key-level bound the sorted set already gets.
"""

import time
import uuid

import redis.asyncio as aioredis

PRESENCE_KEY = "presence:project:{project_id}"
SECTION_KEY = "presence:section:project:{project_id}"
PRESENCE_TTL_SECONDS = 30


def _key(project_id: uuid.UUID) -> str:
    return PRESENCE_KEY.format(project_id=project_id)


def _section_key(project_id: uuid.UUID) -> str:
    return SECTION_KEY.format(project_id=project_id)


async def mark_present(
    redis: aioredis.Redis,
    project_id: uuid.UUID,
    user_id: uuid.UUID,
    section: str | None = None,
) -> None:
    """Record/refresh a user's liveness in a project, and optionally which
    section they're currently viewing."""
    key = _key(project_id)
    await redis.zadd(key, {str(user_id): time.time() + PRESENCE_TTL_SECONDS})
    # Bound the key's lifetime if the project goes quiet entirely.
    await redis.expire(key, PRESENCE_TTL_SECONDS * 2)
    if section is not None:
        section_key = _section_key(project_id)
        await redis.hset(section_key, str(user_id), section)
        await redis.expire(section_key, PRESENCE_TTL_SECONDS * 2)


async def active_presence(
    redis: aioredis.Redis, project_id: uuid.UUID
) -> list[tuple[uuid.UUID, str | None]]:
    """Prune expired entries and return the currently-present user ids, each
    with their last-reported section (None if they've never reported one)."""
    key = _key(project_id)
    await redis.zremrangebyscore(key, 0, time.time())
    # decode_responses=True → members come back as str (stub types it loosely).
    members = await redis.zrange(key, 0, -1)
    ids: list[uuid.UUID] = []
    for m in members:
        try:
            ids.append(uuid.UUID(str(m)))
        except ValueError:
            continue
    if not ids:
        return []
    raw_sections = await redis.hmget(_section_key(project_id), [str(i) for i in ids])
    # decode_responses=True → values come back as str (stub types it loosely).
    sections = [str(s) if s is not None else None for s in raw_sections]
    return list(zip(ids, sections, strict=True))
