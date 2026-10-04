"""GitHub OAuth (FR-1.1), DB-backed half. Needs real Postgres, same as
every integration test in this suite — the external GitHub calls
(exchange_code_for_token, fetch_github_profile) are monkeypatched at the
router's own imported names, mirroring test_auth_deps.py's approach for
auth/deps.py, so only GitHub's own API is mocked, not this app's logic."""

import uuid
from unittest.mock import AsyncMock

import httpx
import pytest

from helpers import make_user
from studio_api.auth import router as auth_router_module
from studio_api.auth.oauth import find_or_create_oauth_user
from studio_api.auth.tokens import mint_oauth_state
from studio_api.settings import get_settings


@pytest.fixture
def github_configured(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    monkeypatch.setenv("STUDIO_GITHUB_CLIENT_ID", "test-client-id")
    monkeypatch.setenv("STUDIO_GITHUB_CLIENT_SECRET", "test-client-secret")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _profile(github_id: int, email: str, name: str = "Ada") -> dict[str, str | None]:
    return {"id": str(github_id), "name": name, "avatar_url": None, "email": email}


async def test_creates_a_new_user_on_first_sign_in(db_session) -> None:  # type: ignore[no-untyped-def]
    user = await find_or_create_oauth_user(db_session, "github", _profile(1, "new@example.com"))
    assert user.email == "new@example.com"
    assert user.oauth_provider == "github"
    assert user.oauth_subject == "1"
    assert user.password_hash is None


async def test_repeat_sign_in_returns_the_same_user(db_session) -> None:  # type: ignore[no-untyped-def]
    profile = _profile(2, "repeat@example.com")
    first = await find_or_create_oauth_user(db_session, "github", profile)
    second = await find_or_create_oauth_user(db_session, "github", profile)
    assert first.id == second.id


async def test_links_to_an_existing_password_account_by_verified_email(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        existing = await make_user(client, "owner")

    from sqlalchemy.ext.asyncio import async_sessionmaker

    from studio_api.db import get_engine

    maker = async_sessionmaker(get_engine(), expire_on_commit=False)
    async with maker() as session:
        linked = await find_or_create_oauth_user(
            session, "github", _profile(3, existing["email"])
        )
        assert str(linked.id) == existing["id"]
        assert linked.oauth_provider == "github"
        # The password login path must still work — linking never clears it.
        assert linked.password_hash is not None


async def test_login_redirects_to_github_with_pkce_and_state(
    github_configured: None, client: httpx.AsyncClient
) -> None:
    async with client:
        r = await client.get(
            "/api/v1/auth/oauth/github/login", follow_redirects=False
        )
    assert r.status_code == 302
    location = r.headers["location"]
    assert location.startswith("https://github.com/login/oauth/authorize?")
    assert "client_id=test-client-id" in location
    assert "code_challenge_method=S256" in location
    assert "state=" in location


async def test_login_is_unavailable_when_not_configured(client: httpx.AsyncClient) -> None:
    async with client:
        r = await client.get(
            "/api/v1/auth/oauth/github/login", follow_redirects=False
        )
    assert r.status_code == 503


async def test_callback_with_an_invalid_state_redirects_to_login_with_an_error(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        r = await client.get(
            "/api/v1/auth/oauth/github/callback?code=x&state=garbage",
            follow_redirects=False,
        )
    assert r.status_code == 302
    assert r.headers["location"].endswith("/login?error=oauth_failed")


async def test_callback_success_issues_tokens_for_a_new_user(
    github_configured: None, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = mint_oauth_state("github", "verifier123")
    monkeypatch.setattr(
        auth_router_module, "exchange_code_for_token", AsyncMock(return_value="gho_fake")
    )
    monkeypatch.setattr(
        auth_router_module,
        "fetch_github_profile",
        AsyncMock(return_value=_profile(99, f"new-{uuid.uuid4().hex[:8]}@example.com")),
    )

    async with client:
        r = await client.get(
            f"/api/v1/auth/oauth/github/callback?code=abc&state={state}",
            follow_redirects=False,
        )
        assert r.status_code == 302
        location = r.headers["location"]
        assert location.startswith("http://localhost:3000/oauth/callback#")
        from urllib.parse import parse_qs, urlsplit

        fragment = parse_qs(urlsplit(location).fragment)
        access_token = fragment["access_token"][0]
        assert fragment["refresh_token"]
        assert fragment["expires_in"]

        me = await client.get(
            "/api/v1/me", headers={"authorization": f"Bearer {access_token}"}
        )
        assert me.status_code == 200


async def test_callback_when_github_call_fails_redirects_with_an_error(
    github_configured: None, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = mint_oauth_state("github", "verifier123")
    monkeypatch.setattr(
        auth_router_module,
        "exchange_code_for_token",
        AsyncMock(side_effect=httpx.HTTPError("boom")),
    )

    async with client:
        r = await client.get(
            f"/api/v1/auth/oauth/github/callback?code=abc&state={state}",
            follow_redirects=False,
        )
    assert r.status_code == 302
    assert r.headers["location"].endswith("/login?error=oauth_failed")
