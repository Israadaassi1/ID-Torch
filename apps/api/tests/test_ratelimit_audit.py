"""Rate limiting + audit log tests (roadmap P1.7, NFR-4)."""

import uuid

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from helpers import PASSWORD, make_project, make_user
from studio_api.models import AuditLog
from studio_api.ratelimit.service import check_rate_limit
from studio_api.redis import get_redis
from studio_api.settings import get_settings

# --- Limiter service --------------------------------------------------------


async def test_rate_limit_window_allows_then_denies() -> None:
    identifier = f"test:{uuid.uuid4().hex}"
    for _ in range(3):
        decision = await check_rate_limit("t", identifier, limit=3, window_seconds=60)
        assert decision.allowed
    denied = await check_rate_limit("t", identifier, limit=3, window_seconds=60)
    assert not denied.allowed
    assert 1 <= denied.retry_after_seconds <= 60


async def test_rate_limit_window_resets() -> None:
    import asyncio

    identifier = f"test:{uuid.uuid4().hex}"
    assert (await check_rate_limit("t", identifier, limit=1, window_seconds=1)).allowed
    assert not (await check_rate_limit("t", identifier, limit=1, window_seconds=1)).allowed
    await asyncio.sleep(1.2)
    assert (await check_rate_limit("t", identifier, limit=1, window_seconds=1)).allowed


# --- Middleware integration --------------------------------------------------


@pytest.fixture
def rate_limited_settings(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    monkeypatch.setenv("STUDIO_RATE_LIMIT_ENABLED", "true")
    monkeypatch.setenv("STUDIO_RATE_LIMIT_AUTH_PER_MINUTE", "3")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()  # monkeypatch restores env; re-cache defaults


async def test_auth_routes_return_429_when_hammered(
    rate_limited_settings: None,
) -> None:
    from studio_api.main import create_app

    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Clear any counter left over from a previous run within the window.
        await get_redis().delete("rl:auth:ip:127.0.0.1")

        body = {"email": "nobody@example.com", "password": "definitely-wrong-pw"}
        statuses = []
        for _ in range(5):
            r = await client.post("/api/v1/auth/login", json=body)
            statuses.append(r.status_code)

        assert statuses[:3] == [401, 401, 401]
        assert statuses[3] == 429 and statuses[4] == 429

        r = await client.post("/api/v1/auth/login", json=body)
        assert r.json()["error"]["code"] == "rate.limited"
        assert int(r.headers["retry-after"]) >= 1

        # Health stays exempt even while auth is limited.
        r = await client.get("/api/v1/health")
        assert r.status_code == 200


async def test_security_headers_present(client: httpx.AsyncClient) -> None:
    async with client:
        r = await client.get("/api/v1/health")
        assert r.status_code == 200
        assert r.headers["x-content-type-options"] == "nosniff"
        assert r.headers["x-frame-options"] == "DENY"
        assert r.headers["referrer-policy"] == "no-referrer"
        assert r.headers["cross-origin-opener-policy"] == "same-origin"
        assert "default-src 'none'" in r.headers["content-security-policy"]
        # Swagger UI keeps a relaxed CSP so its inline assets load.
        r = await client.get("/docs")
        assert "content-security-policy" not in r.headers


# --- Audit trail --------------------------------------------------------------


async def _actions(session: AsyncSession, action: str) -> list[AuditLog]:
    rows = await session.scalars(select(AuditLog).where(AuditLog.action == action))
    return list(rows.all())


async def test_failed_login_is_audited(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user = await make_user(client, "auditee")
        r = await client.post(
            "/api/v1/auth/login", json={"email": user["email"], "password": "wrong-pass-123"}
        )
        assert r.status_code == 401

    rows = await _actions(db_session, "auth.login_failed")
    match = [x for x in rows if x.payload.get("email") == user["email"]]
    assert match and match[0].payload["reason"] == "bad_password"
    assert match[0].ip is not None


async def test_refresh_reuse_is_audited(
    client: httpx.AsyncClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(get_settings(), "refresh_reuse_grace_seconds", 0)
    async with client:
        user = await make_user(client, "reuser")
        tokens = (
            await client.post(
                "/api/v1/auth/login", json={"email": user["email"], "password": PASSWORD}
            )
        ).json()
        first = tokens["refresh_token"]
        await client.post("/api/v1/auth/refresh", json={"refresh_token": first})
        r = await client.post("/api/v1/auth/refresh", json={"refresh_token": first})
        assert r.status_code == 401

    rows = await _actions(db_session, "auth.refresh_reuse_detected")
    assert any(str(x.actor_id) == user["id"] for x in rows)


async def test_privileged_project_actions_are_audited(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        owner = await make_user(client, "owner")
        pid = await make_project(client, owner, name="Auditable")
        r = await client.request(
            "DELETE",
            f"/api/v1/projects/{pid}",
            json={"confirm_name": "Auditable"},
            headers=owner["headers"],
        )
        assert r.status_code == 204

    rows = await _actions(db_session, "project.deleted")
    match = [x for x in rows if x.target == f"project:{pid}"]
    assert match and str(match[0].actor_id) == owner["id"]
