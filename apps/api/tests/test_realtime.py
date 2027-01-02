"""Activity feed + WebSocket gateway tests.

WS tests use Starlette's sync TestClient (real websocket handshake) and a
real Redis: an envelope published on a project channel must arrive on a
subscribed socket — the exact path the browser will use.
"""

import asyncio
import json
import time
import uuid
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import redis as redis_sync
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from helpers import add_member, make_project, make_user
from studio_api.auth import router as auth_router
from studio_api.auth.tokens import mint_oauth_state, pkce_challenge
from studio_api.jobs import service as job_service
from studio_api.main import create_app
from studio_api.realtime import router as realtime
from studio_api.settings import get_settings

# --- Activity feed (async, httpx) -----------------------------------------


async def test_activity_feed_records_domain_events(
    client: httpx.AsyncClient, db_session: Any
) -> None:
    async with client:
        owner = await make_user(client, "owner")
        member = await make_user(client, "member")
        pid = await make_project(client, owner)
        await add_member(client, pid, owner, member, "viewer")

        await job_service.enqueue_job(
            db_session,
            "analysis.t_ok",
            {},
            project_id=uuid.UUID(pid),
            created_by=uuid.UUID(owner["id"]),
        )

        r = await client.get(f"/api/v1/projects/{pid}/activity", headers=member["headers"])
        assert r.status_code == 200
        events = [item["event"] for item in r.json()["items"]]
        # Newest first: job terminal state, membership, creation.
        assert "job.status_changed" in events
        assert "member.added" in events
        assert "project.created" in events

        # Keyset pagination via UUIDv7 cursor.
        r = await client.get(
            f"/api/v1/projects/{pid}/activity?limit=1", headers=member["headers"]
        )
        page = r.json()
        assert len(page["items"]) == 1 and page["next_cursor"] is not None
        r2 = await client.get(
            f"/api/v1/projects/{pid}/activity?limit=1&cursor={page['next_cursor']}",
            headers=member["headers"],
        )
        assert r2.json()["items"][0]["id"] != page["items"][0]["id"]


# --- WebSocket gateway (sync TestClient) -----------------------------------


def _sync_user(tc: TestClient, label: str) -> dict[str, Any]:
    email = f"{label}-{uuid.uuid4().hex[:10]}@example.com"
    r = tc.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "s3cret-passw0rd!", "name": label},
    )
    assert r.status_code == 201, r.text
    r = tc.post(
        "/api/v1/auth/login", json={"email": email, "password": "s3cret-passw0rd!"}
    )
    return {"email": email, "headers": {"authorization": f"Bearer {r.json()['access_token']}"}}


def test_websocket_subscribe_authz_and_delivery() -> None:
    app = create_app()
    with TestClient(app) as tc:
        user = _sync_user(tc, "wsuser")
        r = tc.post("/api/v1/projects", json={"name": "RT"}, headers=user["headers"])
        pid = r.json()["id"]
        channel = f"project:{pid}"

        ticket = tc.get("/api/v1/ws/ticket", headers=user["headers"]).json()["ticket"]

        with tc.websocket_connect(f"/api/v1/ws?ticket={ticket}") as ws:
            # Authorized channel granted; foreign project denied.
            foreign = f"project:{uuid.uuid4()}"
            ws.send_json({"op": "subscribe", "channels": [channel, foreign]})
            ack = ws.receive_json()
            assert ack == {"op": "subscribed", "channels": [channel], "denied": [foreign]}

            # Ping / pong.
            ws.send_json({"op": "ping"})
            assert ws.receive_json() == {"op": "pong"}

            # An envelope published on Redis reaches the socket verbatim.
            envelope = {
                "channel": channel,
                "event": "test.hello",
                "data": {"n": 1},
                "ts": "2026-07-12T00:00:00Z",
            }
            r_sync = redis_sync.Redis.from_url(get_settings().redis_url)
            try:
                r_sync.publish(channel, json.dumps(envelope))
            finally:
                r_sync.close()
            assert ws.receive_json() == envelope

            # Unsubscribe stops delivery (ack only — no assertion on silence).
            ws.send_json({"op": "unsubscribe", "channels": [channel]})
            assert ws.receive_json() == {"op": "unsubscribed", "channels": [channel]}


def test_presence_tracks_subscribed_users() -> None:
    app = create_app()
    with TestClient(app) as tc:
        user = _sync_user(tc, "present")
        r = tc.post("/api/v1/projects", json={"name": "P"}, headers=user["headers"])
        pid = r.json()["id"]
        channel = f"project:{pid}"

        # Nobody present before anyone connects.
        r = tc.get(f"/api/v1/projects/{pid}/presence", headers=user["headers"])
        assert r.status_code == 200 and r.json() == []

        ticket = tc.get("/api/v1/ws/ticket", headers=user["headers"]).json()["ticket"]
        with tc.websocket_connect(f"/api/v1/ws?ticket={ticket}") as ws:
            ws.send_json({"op": "subscribe", "channels": [channel]})
            ws.receive_json()  # subscribed ack → presence marked

            r = tc.get(f"/api/v1/projects/{pid}/presence", headers=user["headers"])
            assert r.status_code == 200
            present = r.json()
            assert len(present) == 1
            assert present[0]["name"] == "present"


def test_presence_requires_membership() -> None:
    app = create_app()
    with TestClient(app) as tc:
        owner = _sync_user(tc, "owner")
        outsider = _sync_user(tc, "outsider")
        pid = tc.post("/api/v1/projects", json={"name": "P"}, headers=owner["headers"]).json()[
            "id"
        ]
        # Outsider cannot read presence — existence is not leaked.
        r = tc.get(f"/api/v1/projects/{pid}/presence", headers=outsider["headers"])
        assert r.status_code == 404


def test_websocket_ticket_is_single_use_and_required() -> None:
    app = create_app()
    with TestClient(app) as tc:
        user = _sync_user(tc, "wsuser")
        ticket = tc.get("/api/v1/ws/ticket", headers=user["headers"]).json()["ticket"]

        # First use succeeds.
        with tc.websocket_connect(f"/api/v1/ws?ticket={ticket}") as ws:
            ws.send_json({"op": "ping"})
            assert ws.receive_json() == {"op": "pong"}

        # Reuse is rejected with close code 4401.
        with tc.websocket_connect(f"/api/v1/ws?ticket={ticket}") as ws:
            try:
                ws.receive_json()
                raise AssertionError("expected disconnect")
            except WebSocketDisconnect as exc:
                assert exc.code == 4401

        # Missing ticket rejected.
        with tc.websocket_connect("/api/v1/ws") as ws:
            try:
                ws.receive_json()
                raise AssertionError("expected disconnect")
            except WebSocketDisconnect as exc:
                assert exc.code == 4401


def test_websocket_ticket_from_an_api_key_keeps_its_project_limit() -> None:
    app = create_app()
    with TestClient(app) as tc:
        user = _sync_user(tc, "keyed")

        def post(url: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
            r = tc.post(url, json=body, headers=user["headers"])
            assert r.status_code == 201, r.text
            return dict(r.json())

        a, b = (post("/api/v1/projects", {"name": n})["id"] for n in ("A", "B"))
        channels = [f"project:{a}", f"project:{b}"]
        channels += [
            "conv:" + post(f"/api/v1/projects/{p}/conversations")["id"] for p in (a, b)
        ]
        key = post(f"/api/v1/projects/{a}/api-keys", {"name": "ws"})["key"]
        ticket = tc.get("/api/v1/ws/ticket", headers={"authorization": f"Bearer {key}"}).json()

        with tc.websocket_connect(f"/api/v1/ws?ticket={ticket['ticket']}") as ws:
            ws.send_json({"op": "subscribe", "channels": channels})
            ack = ws.receive_json()
        assert ack["channels"] == [channels[0], channels[2]]
        assert ack["denied"] == [channels[1], channels[3]]


# --- Access that ends while the socket is open --------------------------------


def _quick_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(realtime, "RECHECK_SECONDS", 0.2)


def _listeners(channel: str) -> int:
    client = redis_sync.Redis.from_url(get_settings().redis_url)
    try:
        return int(client.publish(channel, "{}"))
    finally:
        client.close()


def _frames_until_pong(ws: Any) -> list[dict[str, Any]]:
    """Everything already sent, after the checks have had time to run."""
    time.sleep(1.0)
    ws.send_json({"op": "ping"})
    frames = []
    while (frame := ws.receive_json()) != {"op": "pong"}:
        frames.append(frame)
    return frames


def _project_with_member(tc: TestClient) -> tuple[dict[str, Any], dict[str, Any], str, str]:
    owner, member = _sync_user(tc, "owner"), _sync_user(tc, "member")
    pid = tc.post("/api/v1/projects", json={"name": "A"}, headers=owner["headers"]).json()["id"]
    member["id"] = tc.get("/api/v1/me", headers=member["headers"]).json()["id"]
    r = tc.post(
        f"/api/v1/projects/{pid}/members",
        json={"email": member["email"], "role": "editor"},
        headers=owner["headers"],
    )
    r = tc.post(f"/api/v1/invitations/{r.json()['token']}/accept", headers=member["headers"])
    assert r.status_code == 200, r.text
    conv = tc.post(f"/api/v1/projects/{pid}/conversations", headers=owner["headers"]).json()["id"]
    return owner, member, pid, conv


def _ticket(tc: TestClient, headers: dict[str, str]) -> str:
    return str(tc.get("/api/v1/ws/ticket", headers=headers).json()["ticket"])


@pytest.mark.parametrize("how", ["removed", "project deleted"])
def test_an_open_socket_loses_the_channels_it_may_no_longer_hear(
    monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    _quick_checks(monkeypatch)
    with TestClient(create_app()) as tc:
        owner, member, pid, conv = _project_with_member(tc)
        mine = tc.post(
            "/api/v1/projects", json={"name": "Mine"}, headers=member["headers"]
        ).json()["id"]
        lost = [f"project:{pid}", f"conv:{conv}"]
        kept = f"project:{mine}"
        with tc.websocket_connect(f"/api/v1/ws?ticket={_ticket(tc, member['headers'])}") as ws:
            ws.send_json({"op": "subscribe", "channels": [*lost, kept]})
            assert ws.receive_json()["denied"] == []
            assert _frames_until_pong(ws) == []  # checked, and nothing taken away

            if how == "removed":
                r = tc.delete(
                    f"/api/v1/projects/{pid}/members/{member['id']}", headers=owner["headers"]
                )
            else:
                r = tc.request(
                    "DELETE",
                    f"/api/v1/projects/{pid}",
                    json={"confirm_name": "A"},
                    headers=owner["headers"],
                )
            assert r.status_code == 204, r.text
            assert _frames_until_pong(ws) == [{"op": "unsubscribed", "channels": lost}]

            assert [_listeners(channel) for channel in [*lost, kept]] == [0, 0, 1]
            ws.send_json({"op": "subscribe", "channels": lost})
            while (ack := ws.receive_json()).get("op") != "subscribed":
                pass  # what _listeners published to the kept channel
            assert ack["denied"] == lost


def test_revoking_an_api_key_closes_its_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    _quick_checks(monkeypatch)
    with TestClient(create_app()) as tc:
        user = _sync_user(tc, "keyed")
        headers = user["headers"]
        pid = tc.post("/api/v1/projects", json={"name": "A"}, headers=headers).json()["id"]
        url = f"/api/v1/projects/{pid}/api-keys"
        key = tc.post(url, json={"name": "ws"}, headers=headers).json()
        ticket = _ticket(tc, {"authorization": f"Bearer {key['key']}"})
        with tc.websocket_connect(f"/api/v1/ws?ticket={ticket}") as ws:
            ws.send_json({"op": "subscribe", "channels": [f"project:{pid}"]})
            ws.receive_json()
            assert _frames_until_pong(ws) == []

            assert tc.post(f"{url}/{key['id']}/revoke", headers=headers).status_code == 200
            with pytest.raises(WebSocketDisconnect) as closed:
                _frames_until_pong(ws)
            assert closed.value.code == 4401


def test_removing_an_unverified_password_closes_its_sockets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _quick_checks(monkeypatch)
    with TestClient(create_app()) as tc:
        squatter = _sync_user(tc, "squatter")
        profile = {
            "id": uuid.uuid4().hex, "name": "Owner", "avatar_url": None, "email": squatter["email"],
        }
        monkeypatch.setattr(auth_router, "exchange_google_code", AsyncMock(return_value="t"))
        monkeypatch.setattr(auth_router, "fetch_google_profile", AsyncMock(return_value=profile))
        unused = _ticket(tc, squatter["headers"])
        with tc.websocket_connect(f"/api/v1/ws?ticket={_ticket(tc, squatter['headers'])}") as ws:
            assert _frames_until_pong(ws) == []
            r = tc.get(
                "/api/v1/auth/oauth/google/callback",
                params={"code": "c", "state": mint_oauth_state("google", pkce_challenge("v"))},
                headers={"cookie": "studio-oauth-google=v"},
                follow_redirects=False,
            )
            assert "password_removed=1" in r.headers["location"]
            with pytest.raises(WebSocketDisconnect) as closed:
                _frames_until_pong(ws)
            assert closed.value.code == 4401
        with tc.websocket_connect(f"/api/v1/ws?ticket={unused}") as ws:
            with pytest.raises(WebSocketDisconnect) as closed:
                _frames_until_pong(ws)
                _frames_until_pong(ws)
            assert closed.value.code == 4401


@pytest.mark.parametrize("how", ["fails", "hangs"])
def test_a_socket_that_cannot_be_rechecked_is_closed(
    monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    _quick_checks(monkeypatch)
    monkeypatch.setattr(realtime, "RECHECK_TIMEOUT_SECONDS", 0.3)
    monkeypatch.setattr(realtime, "MAX_UNCHECKED_SECONDS", 0.5)
    with TestClient(create_app()) as tc:
        user = _sync_user(tc, "outage")
        with tc.websocket_connect(f"/api/v1/ws?ticket={_ticket(tc, user['headers'])}") as ws:
            ws.send_json({"op": "ping"})
            ws.receive_json()

            async def down(*_: Any) -> None:
                if how == "hangs":
                    await asyncio.sleep(3600)
                raise OSError("database unreachable")

            monkeypatch.setattr(realtime, "_access", down)
            with pytest.raises(WebSocketDisconnect) as closed:
                _frames_until_pong(ws)
                _frames_until_pong(ws)
            assert closed.value.code == 1011
