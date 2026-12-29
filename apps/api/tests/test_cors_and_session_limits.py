"""What a browser on the web app's origin sees from limited and failed
requests, and the separate limit for token refresh and logout."""

import hashlib
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from helpers import PASSWORD, make_user
from studio_api import observability
from studio_api.redis import get_redis
from studio_api.settings import get_settings

ORIGIN = "http://localhost:3000"
BROWSER = {"origin": ORIGIN}


@pytest.fixture
async def limited(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[None]:
    monkeypatch.setenv("STUDIO_RATE_LIMIT_ENABLED", "true")
    monkeypatch.setenv("STUDIO_RATE_LIMIT_AUTH_PER_MINUTE", "3")
    monkeypatch.setenv("STUDIO_RATE_LIMIT_SESSION_IP_PER_MINUTE", "8")
    get_settings.cache_clear()
    keys = ("rl:auth:ip:127.0.0.1", "rl:session-ip:127.0.0.1")
    await get_redis().delete(*keys)
    yield
    await get_redis().delete(*keys)
    get_settings.cache_clear()


def _client(app: Any = None) -> httpx.AsyncClient:
    from studio_api.main import create_app

    transport = httpx.ASGITransport(app=app or create_app(), raise_app_exceptions=False)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


def _assert_readable(response: httpx.Response) -> None:
    assert response.headers["access-control-allow-origin"] == ORIGIN
    assert response.headers["access-control-allow-credentials"] == "true"
    exposed = response.headers["access-control-expose-headers"].lower()
    assert "retry-after" in exposed and "x-request-id" in exposed
    assert response.headers["x-request-id"]
    assert response.headers["x-content-type-options"] == "nosniff"


async def test_a_429_can_be_read_by_the_web_app(limited: None) -> None:
    body = {"email": "nobody@example.com", "password": "definitely-wrong-pw"}
    async with _client() as client:
        for _ in range(3):
            await client.post("/api/v1/auth/login", json=body, headers=BROWSER)
        r = await client.post("/api/v1/auth/login", json=body, headers=BROWSER)
        assert r.status_code == 429
        assert r.json()["error"]["code"] == "rate.limited"
        assert int(r.headers["retry-after"]) >= 1
        _assert_readable(r)

        r = await client.post(
            "/api/v1/auth/login", json=body, headers={"origin": "http://evil.example"}
        )
        assert "access-control-allow-origin" not in r.headers


async def test_preflights_are_answered_without_being_counted(limited: None) -> None:
    async with _client() as client:
        for _ in range(6):
            r = await client.options(
                "/api/v1/auth/login",
                headers={**BROWSER, "access-control-request-method": "POST"},
            )
            assert r.status_code == 200
        assert r.headers["x-content-type-options"] == "nosniff"
        assert await get_redis().get("rl:auth:ip:127.0.0.1") is None


async def test_an_unhandled_500_can_be_read_by_the_web_app_and_is_counted() -> None:
    from studio_api.main import create_app

    app = create_app()

    @app.get("/api/v1/boom")
    async def boom() -> None:
        raise RuntimeError("secret detail")

    def count() -> float:
        return observability.REQUESTS.labels("GET", "/api/v1/boom", "500")._value.get()

    before = count()
    async with _client(app) as client:
        r = await client.get("/api/v1/boom", headers={**BROWSER, "x-request-id": "abc123"})
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "internal.error"
    assert "secret detail" not in r.text
    assert r.headers["x-request-id"] == "abc123"
    _assert_readable(r)
    assert count() == before + 1


async def test_page_loads_do_not_use_up_the_sign_in_limit(limited: None) -> None:
    async with _client() as client:
        user = await make_user(client, "reloader")  # register + login: 2 of 3
        login = {"email": user["email"], "password": PASSWORD}
        await get_redis().delete("rl:auth:ip:127.0.0.1")
        token = (await client.post("/api/v1/auth/login", json=login)).json()["refresh_token"]

        for _ in range(6):  # each reload rotates the token
            r = await client.post("/api/v1/auth/refresh", json={"refresh_token": token})
            assert r.status_code == 200, r.text
            token = r.json()["refresh_token"]
        r = await client.post("/api/v1/auth/logout", json={"refresh_token": token})
        assert r.status_code == 204

        # Sign-in keeps its own, strict count.
        statuses = [
            (await client.post("/api/v1/auth/login", json=login)).status_code for _ in range(3)
        ]
        assert statuses == [200, 200, 429]


async def test_one_token_is_limited_and_never_stored_raw(limited: None) -> None:
    token = f"made-up-{uuid.uuid4().hex}"
    body = {"refresh_token": token}
    async with _client() as client:
        statuses = [
            (await client.post("/api/v1/auth/refresh", json=body)).status_code for _ in range(4)
        ]
        assert statuses == [401, 401, 401, 429]
        # Another token from the same address still gets through.
        r = await client.post("/api/v1/auth/refresh", json={"refresh_token": token + "x"})
        assert r.status_code == 401

    digest = hashlib.sha256(token.encode()).hexdigest()
    assert await get_redis().get(f"rl:session-token:{digest}") is not None
    assert not [key async for key in get_redis().scan_iter(f"*{token}*")]


async def test_one_address_has_a_ceiling_whatever_it_sends(limited: None) -> None:
    async with _client() as client:
        bodies: list[Any] = [{"refresh_token": uuid.uuid4().hex} for _ in range(5)]
        bodies += [{}, [], {"refresh_token": 7}, {"refresh_token": "one-too-many"}]
        statuses = [
            (await client.post("/api/v1/auth/refresh", json=b)).status_code for b in bodies
        ]
    assert statuses == [401] * 5 + [422] * 3 + [429]
