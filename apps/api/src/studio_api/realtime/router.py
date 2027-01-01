"""Realtime WebSocket gateway (docs/05-api-spec.md §3, docs/02-architecture.md §2.3).

Flow:
  1. GET /api/v1/ws/ticket (bearer-authenticated) → one-time ticket, 60s TTL
  2. WSS /api/v1/ws?ticket=...  → single multiplexed socket
  3. client frames: {op: subscribe|unsubscribe|ping, channels: [...]}
  4. server forwards Redis pub/sub envelopes for authorized channels

Channel authorization: `project:{id}` requires project membership. It is
checked again while the socket is open: lost membership or a deleted project
drops those channels, a revoked API key, ended session or deleted user closes the socket.
Close codes: 4401 invalid/expired ticket or credential no longer valid, 1011
access could not be re-checked.
"""

import asyncio
import contextlib
import logging
import random
import secrets
import time
import uuid
from collections.abc import Collection
from typing import Annotated, Any

import redis.asyncio as aioredis
from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from redis.asyncio.client import PubSub
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from studio_api.auth.deps import CurrentUser
from studio_api.db import get_engine, get_session
from studio_api.models import ApiKey, Conversation, Project, ProjectMember, Role, User
from studio_api.projects.deps import ProjectCtx, require_project_role
from studio_api.projects.scope import key_project, limit_to_project
from studio_api.realtime import presence
from studio_api.redis import get_redis
from studio_api.settings import get_settings

logger = logging.getLogger("studio.realtime")

router = APIRouter(tags=["realtime"])

TICKET_TTL_SECONDS = 60
TICKET_KEY = "ws:ticket:{token}"
# (user, session epoch, API key's project, API key); the last two only with a key.
Credential = tuple[uuid.UUID, int, uuid.UUID | None, uuid.UUID | None]

# How long an open socket can outlive the access it was granted on: one interval
# plus one check, or MAX_UNCHECKED_SECONDS when the checks themselves fail.
RECHECK_SECONDS = 20.0
RECHECK_TIMEOUT_SECONDS = 5.0
MAX_UNCHECKED_SECONDS = 40.0


@router.get("/ws/ticket")
async def create_ws_ticket(
    user: CurrentUser, session: Annotated[AsyncSession, Depends(get_session)]
) -> dict[str, str]:
    token = secrets.token_urlsafe(32)
    # "user:epoch:project:key", the last two empty without an API key. The socket
    # keeps the key's limit, and ends when the key or the session does.
    scope = key_project(session)
    key = "" if scope is None else session.info["api_key_id"]
    value = f"{user.id}:{user.session_epoch}:{scope or ''}:{key}"
    await get_redis().set(TICKET_KEY.format(token=token), value, ex=TICKET_TTL_SECONDS)
    return {"ticket": token}


async def _redeem_ticket(
    client: aioredis.Redis, token: str
) -> Credential | None:
    """One-time redemption: read + delete atomically."""
    value = await client.getdel(TICKET_KEY.format(token=token))
    if value is None:
        return None
    text = value if isinstance(value, str) else value.decode()
    user_id, epoch, scope, key_id = text.split(":")
    return (
        uuid.UUID(user_id),
        int(epoch),
        uuid.UUID(scope) if scope else None,
        uuid.UUID(key_id) if key_id else None,
    )


def _session(scope: uuid.UUID | None) -> AsyncSession:
    session = async_sessionmaker(get_engine(), expire_on_commit=False)()
    if scope is not None:
        limit_to_project(session, scope)
    return session


async def _access(
    user_id: uuid.UUID,
    epoch: int,
    scope: uuid.UUID | None,
    key_id: uuid.UUID | None,
    project_ids: Collection[uuid.UUID],
) -> set[uuid.UUID] | None:
    """Which of these projects the socket may still hear, in one round however
    many channels it holds; None once the credential itself is dead."""
    async with _session(scope) as session:
        credential = select(User.id).where(
            User.id == user_id, User.session_epoch == epoch, User.deleted_at.is_(None)
        )
        if key_id is not None:
            credential = credential.join(ApiKey, ApiKey.user_id == User.id).where(
                ApiKey.id == key_id, ApiKey.revoked_at.is_(None)
            )
        if await session.scalar(credential) is None:
            return None
        if not project_ids:
            return set()
        rows = await session.scalars(
            select(ProjectMember.project_id)
            .join(Project, Project.id == ProjectMember.project_id)
            .where(
                ProjectMember.user_id == user_id,
                ProjectMember.project_id.in_(project_ids),
                Project.deleted_at.is_(None),
            )
        )
        return set(rows.all())


async def _authorize_channel(
    channel: str,
    user_id: uuid.UUID,
    epoch: int,
    scope: uuid.UUID | None,
    key_id: uuid.UUID | None,
) -> uuid.UUID | None:
    """`project:{uuid}` / `conv:{uuid}` → the owning project, if the caller is a
    member of it. Unknown channel shapes are denied."""
    kind, _, ident = channel.partition(":")
    if kind not in ("project", "conv") or not ident:
        return None
    try:
        entity_id = uuid.UUID(ident)
    except ValueError:
        return None
    project_id = entity_id
    if kind == "conv":
        async with _session(scope) as session:
            conversation = await session.get(Conversation, entity_id)
        if conversation is None:
            return None
        project_id = conversation.project_id
    allowed = await _access(user_id, epoch, scope, key_id, [project_id])
    return project_id if allowed else None


async def _watch_access(
    websocket: WebSocket,
    pubsub: PubSub,
    channels: dict[str, uuid.UUID],
    present_in: set[uuid.UUID],
    credential: Credential,
) -> int:
    """Re-checks an open socket. Drops what it may no longer hear; returns the
    close code once it may not stay open at all."""
    checked = time.monotonic()
    while True:
        # Jittered so sockets that reconnected together do not query together.
        await asyncio.sleep(RECHECK_SECONDS * random.uniform(0.8, 1.0))
        held = dict(channels)  # a later subscribe was authorized after this
        started = time.monotonic()  # what was read is at least this fresh
        try:
            allowed = await asyncio.wait_for(
                _access(*credential, set(held.values())), RECHECK_TIMEOUT_SECONDS
            )
        except Exception:  # noqa: BLE001 — tolerated, but not for long
            logger.warning("websocket access check failed", exc_info=True)
            if time.monotonic() - checked >= MAX_UNCHECKED_SECONDS:
                return 1011
            continue
        checked = started
        if allowed is None:
            return 4401
        lost = [channel for channel, project in held.items() if project not in allowed]
        if not lost:
            continue
        await pubsub.unsubscribe(*lost)
        for channel in lost:
            channels.pop(channel, None)
            present_in.discard(held[channel])
        await websocket.send_json({"op": "unsubscribed", "channels": lost})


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
    watch_tasks: list[asyncio.Task[Any]] = []
    try:
        token = websocket.query_params.get("ticket", "")
        redeemed = await _redeem_ticket(redis, token) if token else None
        if redeemed is None:
            await websocket.close(code=4401, reason="invalid or expired ticket")
            return
        user_id = redeemed[0]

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
        channels: dict[str, uuid.UUID] = {}  # subscribed channel -> its project
        # "Viewing what" (FR-16.6): the client reports its current section
        # (e.g. "models") on ping/subscribe frames; carried forward across
        # frames that don't repeat it, so a plain ping keeps the last-known
        # section fresh rather than clearing it.
        current_section: str | None = None

        async def receive() -> None:
            nonlocal current_section
            while True:
                frame = await websocket.receive_json()
                op = frame.get("op")
                section = frame.get("section")
                if isinstance(section, str):
                    current_section = section
                if op == "ping":
                    for project_id in list(present_in):  # the watcher edits it
                        await presence.mark_present(redis, project_id, user_id, current_section)
                    await websocket.send_json({"op": "pong"})
                elif op in ("subscribe", "unsubscribe"):
                    requested = [c for c in frame.get("channels", []) if isinstance(c, str)]
                    if op == "unsubscribe":
                        if requested:
                            await pubsub.unsubscribe(*requested)
                        for channel in requested:
                            channels.pop(channel, None)
                            pid = _project_channel_id(channel)
                            if pid is not None:
                                present_in.discard(pid)
                        await websocket.send_json({"op": "unsubscribed", "channels": requested})
                        continue
                    granted: list[str] = []
                    denied: list[str] = []
                    for channel in requested:
                        owner = await _authorize_channel(channel, *redeemed)
                        if owner is not None:
                            channels[channel] = owner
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

        receiving = asyncio.create_task(receive())
        watching = asyncio.create_task(
            _watch_access(websocket, pubsub, channels, present_in, redeemed)
        )
        watch_tasks = [receiving, watching]
        await asyncio.wait(watch_tasks, return_when=asyncio.FIRST_COMPLETED)
        if receiving.done():
            receiving.result()  # raises the disconnect
        else:
            code = watching.result()
            forward_task.cancel()
            await websocket.close(code=code, reason="access no longer valid")
    except (WebSocketDisconnect, asyncio.CancelledError):
        pass  # cancelled at app shutdown, perhaps just as the client left
    except Exception:  # noqa: BLE001 — a gateway connection must die quietly
        logger.warning("websocket connection error", exc_info=True)
    finally:
        tasks = [t for t in (forward_task, *watch_tasks) if t is not None]
        for task in tasks:
            task.cancel()
        # Close quietly no matter what — including when the handler itself is
        # being cancelled at app shutdown (CancelledError is a BaseException, so
        # suppress(Exception) alone lets it escape mid-cleanup and surface as a
        # teardown error). One by one, so none keeps the next from running.
        with contextlib.suppress(Exception, asyncio.CancelledError):
            await asyncio.gather(*tasks, return_exceptions=True)
        with contextlib.suppress(Exception, asyncio.CancelledError):
            await pubsub.aclose()  # type: ignore[no-untyped-call]  # redis-py stub gap
        with contextlib.suppress(Exception, asyncio.CancelledError):
            await redis.aclose()
