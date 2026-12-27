"""Activity feed + WebSocket gateway tests.

WS tests use Starlette's sync TestClient (real websocket handshake) and a
real Redis: an envelope published on a project channel must arrive on a
subscribed socket — the exact path the browser will use.
"""

import json
import uuid
from typing import Any

import httpx
import redis as redis_sync
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from helpers import add_member, make_project, make_user
from studio_api.jobs import service as job_service
from studio_api.main import create_app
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
    return {"headers": {"authorization": f"Bearer {r.json()['access_token']}"}}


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
