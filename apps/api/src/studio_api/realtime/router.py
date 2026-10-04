"""Realtime WebSocket gateway (docs/05-api-spec.md §3, docs/02-architecture.md §2.3).

Flow:
  1. GET /api/v1/ws/ticket (bearer-authenticated) → one-time ticket, 60s TTL
  2. WSS /api/v1/ws?ticket=...  → single multiplexed socket
  3. client frames: {op: subscribe|unsubscribe|ping, channels: [...]}
  4. server forwards Redis pub/sub envelopes for authorized channels

Channel authorization: `project:{id}` requires project membership.
Close codes: 4401 invalid/expired ticket.
"""

import asyncio
import contextlib
import logging
import secrets
import uuid
from typing import Annotated

import redis.asyncio as aioredis
from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from studio_api.auth.deps import CurrentUser
from studio_api.db import get_engine
from studio_api.models import ProjectMember, Role, User
from studio_api.projects.deps import ProjectCtx, require_project_role
from studio_api.realtime import presence
from studio_api.redis import get_redis
from studio_api.settings import get_settings

logger = logging.getLogger("studio.realtime")

router = APIRouter(tags=["realtime"])

TICKET_TTL_SECONDS = 60
TICKET_KEY = "ws:ticket:{token}"


@router.get("/ws/ticket")
async def create_ws_ticket(user: CurrentUser) -> dict[str, str]:
    token = secrets.token_urlsafe(32)
    await get_redis().set(TICKET_KEY.format(token=token), str(user.id), ex=TICKET_TTL_SECONDS)
    return {"ticket": token}


async def _redeem_ticket(client: aioredis.Redis, token: str) -> uuid.UUID | None:
    """One-time redemption: read + delete atomically."""
    value = await client.getdel(TICKET_KEY.format(token=token))
    if value is None:
        return None
    return uuid.UUID(value if isinstance(value, str) else value.decode())


async def _authorize_channel(channel: str, user_id: uuid.UUID) -> bool:
    """`project:{uuid}` / `conv:{uuid}` → membership check on the owning
    project. Unknown channel shapes are denied."""
    kind, _, ident = channel.partition(":")
    if kind not in ("project", "conv") or not ident:
        return False
    try:
        entity_id = uuid.UUID(ident)
    except ValueError:
        return False
    sessions = async_sessionmaker(get_engine(), expire_on_commit=False)
    async with sessions() as session:
        if kind == "conv":
            from studio_api.models import Conversation

            conversation = await session.get(Conversation, entity_id)
            if conversation is None:
                return False
            project_id = conversation.project_id
        else:
            project_id = entity_id
        member = await session.get(ProjectMember, (project_id, user_id))
    return member is not None


def _project_channel_id(channel: str) -> uuid.UUID | None:
    """Return the project id for a `project:{uuid}` channel, else None."""
    kind, _, ident = channel.partition(":")
    if kind != "project" or not ident:
        return None
    try:
        return uuid.UUID(ident)
    except ValueError:
        return None


@router.get("/projects/{project_id}/presence")
async def get_presence(
    ctx: Annotated[ProjectCtx, Depends(require_project_role(Role.viewer))],
) -> list[dict[str, str | None]]:
    """Users currently active in the project, each with the section they last
    reported viewing (FR-16.6)."""
    pairs = await presence.active_presence(get_redis(), ctx.project.id)
    if not pairs:
        return []
    sections = dict(pairs)
    rows = await ctx.session.scalars(select(User).where(User.id.in_(sections)))
    return [{"id": str(u.id), "name": u.name, "section": sections[u.id]} for u in rows.all()]


@router.websocket("/ws")
async def websocket_gateway(websocket: WebSocket) -> None:
    await websocket.accept()

    redis = aioredis.from_url(get_settings().redis_url, decode_responses=True)
    pubsub = redis.pubsub()
    forward_task: asyncio.Task[None] | None = None
    try:
        token = websocket.query_params.get("ticket", "")
        user_id = await _redeem_ticket(redis, token) if token else None
        if user_id is None:
            await websocket.close(code=4401, reason="invalid or expired ticket")
            return

        # pubsub.listen() requires at least one subscription; a private
        # per-connection channel keeps the loop alive from the start.
        await pubsub.subscribe(f"ws:conn:{uuid.uuid4().hex}")

        async def forward() -> None:
            async for message in pubsub.listen():
                if message["type"] == "message":
                    await websocket.send_text(message["data"])

        forward_task = asyncio.create_task(forward())

        # Projects this socket is present in; refreshed on every heartbeat.
        present_in: set[uuid.UUID] = set()
        # "Viewing what" (FR-16.6): the client reports its current section
        # (e.g. "models") on ping/subscribe frames; carried forward across
        # frames that don't repeat it, so a plain ping keeps the last-known
        # section fresh rather than clearing it.
        current_section: str | None = None

        while True:
            frame = await websocket.receive_json()
            op = frame.get("op")
            section = frame.get("section")
            if isinstance(section, str):
                current_section = section
            if op == "ping":
                for project_id in present_in:
                    await presence.mark_present(redis, project_id, user_id, current_section)
                await websocket.send_json({"op": "pong"})
            elif op in ("subscribe", "unsubscribe"):
                requested = [c for c in frame.get("channels", []) if isinstance(c, str)]
                if op == "unsubscribe":
                    if requested:
                        await pubsub.unsubscribe(*requested)
                    for channel in requested:
                        pid = _project_channel_id(channel)
                        if pid is not None:
                            present_in.discard(pid)
                    await websocket.send_json({"op": "unsubscribed", "channels": requested})
                    continue
                granted: list[str] = []
                denied: list[str] = []
                for channel in requested:
                    if await _authorize_channel(channel, user_id):
                        await pubsub.subscribe(channel)
                        granted.append(channel)
                        pid = _project_channel_id(channel)
                        if pid is not None:
                            present_in.add(pid)
                            await presence.mark_present(redis, pid, user_id, current_section)
                    else:
                        denied.append(channel)
                await websocket.send_json(
                    {"op": "subscribed", "channels": granted, "denied": denied}
                )
            else:
                await websocket.send_json({"op": "error", "message": f"unknown op {op!r}"})
    except WebSocketDisconnect:
        pass
    except Exception:  # noqa: BLE001 — a gateway connection must die quietly
        logger.warning("websocket connection error", exc_info=True)
    finally:
        if forward_task is not None:
            forward_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await forward_task
        # Close quietly no matter what — including when the handler itself is
        # being cancelled at app shutdown (CancelledError is a BaseException, so
        # suppress(Exception) alone lets it escape mid-cleanup and surface as a
        # teardown error).
        with contextlib.suppress(Exception, asyncio.CancelledError):
            await pubsub.aclose()  # type: ignore[no-untyped-call]  # redis-py stub gap
            await redis.aclose()
