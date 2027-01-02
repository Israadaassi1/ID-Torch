"""GitHub and Google sign-in (FR-1.1), DB-backed half. Needs real Postgres,
same as every integration test in this suite — the external calls
(exchange_code_for_token, fetch_github_profile and the Google pair) are monkeypatched at the
router's own imported names, mirroring test_auth_deps.py's approach for
auth/deps.py, so only the provider's own API is mocked, not this app's logic."""

import asyncio
import uuid
from datetime import UTC, datetime
from http.cookies import SimpleCookie
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import async_sessionmaker

from conftest import API_DIR, TEST_DB_URL
from helpers import PASSWORD, make_project, make_user
from studio_api.auth import router as auth_router_module
from studio_api.auth import service
from studio_api.auth.oauth import find_or_create_oauth_user
from studio_api.auth.service import issue_token_pair
from studio_api.auth.tokens import mint_oauth_state, pkce_challenge, verify_oauth_state
from studio_api.db import dispose_engine, get_engine
from studio_api.errors import ApiError
from studio_api.models import OAuthIdentity, User
from studio_api.settings import get_settings


@pytest.fixture
def github_configured(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    monkeypatch.setenv("STUDIO_GITHUB_CLIENT_ID", "test-client-id")
    monkeypatch.setenv("STUDIO_GITHUB_CLIENT_SECRET", "test-client-secret")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def google_configured(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    monkeypatch.setenv("STUDIO_GOOGLE_CLIENT_ID", "google-client-id")
    monkeypatch.setenv("STUDIO_GOOGLE_CLIENT_SECRET", "google-client-secret")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _started(provider: str, client: str = "") -> tuple[str, dict[str, str]]:
    """The state and cookie of a sign-in this browser started, with verifier "v"."""
    state = mint_oauth_state(provider, pkce_challenge("v"), client)
    return state, {"cookie": f"studio-oauth-{provider}=v"}


async def _links(session, user_id) -> set[tuple[str, str]]:  # type: ignore[no-untyped-def]
    rows = await session.execute(
        select(OAuthIdentity.provider, OAuthIdentity.subject).where(
            OAuthIdentity.user_id == user_id
        )
    )
    return {(p, s) for p, s in rows}


def _profile(github_id: int, email: str, name: str = "Ada") -> dict[str, str | None]:
    return {"id": str(github_id), "name": name, "avatar_url": None, "email": email}


async def _sign_in(session, provider: str, profile: dict[str, str | None]) -> User:  # type: ignore[no-untyped-def]
    return (await find_or_create_oauth_user(session, provider, profile))[0]


async def test_creates_a_new_user_on_first_sign_in(db_session) -> None:  # type: ignore[no-untyped-def]
    user = await _sign_in(db_session, "github", _profile(1, "new@example.com"))
    assert user.email == "new@example.com"
    assert await _links(db_session, user.id) == {("github", "1")}
    assert user.password_hash is None


async def test_repeat_sign_in_returns_the_same_user(db_session) -> None:  # type: ignore[no-untyped-def]
    profile = _profile(2, "repeat@example.com")
    first = await _sign_in(db_session, "github", profile)
    second = await _sign_in(db_session, "github", profile)
    assert first.id == second.id


async def test_links_to_an_existing_password_account_by_verified_email(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        existing = await make_user(client, "owner")

    maker = async_sessionmaker(get_engine(), expire_on_commit=False)
    async with maker() as session:
        linked = await _sign_in(
            session, "github", _profile(3, existing["email"])
        )
        assert str(linked.id) == existing["id"]
        assert await _links(session, linked.id) == {("github", "3")}


async def test_the_first_link_ends_all_access_gained_with_an_unverified_password(
    client: httpx.AsyncClient, db_session
) -> None:  # type: ignore[no-untyped-def]
    async with client:
        squatter = await make_user(client, "victim")
        login = {"email": squatter["email"], "password": PASSWORD}
        refresh = (await client.post("/api/v1/auth/login", json=login)).json()["refresh_token"]
        pid = await make_project(client, squatter)
        key = await client.post(
            f"/api/v1/projects/{pid}/api-keys", json={"name": "k"}, headers=squatter["headers"]
        )
        assert key.status_code == 201, key.text
        key_headers = {"authorization": f"Bearer {key.json()['key']}"}
        project = f"/api/v1/projects/{pid}"
        for headers in (squatter["headers"], key_headers):
            assert (await client.get(project, headers=headers)).status_code == 200

        google = _profile(40, squatter["email"])
        user, removed = await find_or_create_oauth_user(db_session, "google", google)
        assert removed
        assert str(user.id) == squatter["id"]  # the account and its projects stay

        for headers in (squatter["headers"], key_headers):
            assert (await client.get(project, headers=headers)).status_code == 401
        assert (await client.post("/api/v1/auth/login", json=login)).status_code == 401
        r = await client.post("/api/v1/auth/refresh", json={"refresh_token": refresh})
        assert r.status_code == 401

        # The owner's own session works, and later sign-ins leave it alone.
        access, *_ = await issue_token_pair(db_session, user.id, None, None)
        for provider, subject in (("google", 40), ("github", 41)):
            _, removed = await find_or_create_oauth_user(
                db_session, provider, _profile(subject, squatter["email"])
            )
            assert not removed
        mine = {"authorization": f"Bearer {access}"}
        assert (await client.get(project, headers=mine)).status_code == 200


async def test_an_account_linked_before_keeps_its_password(
    client: httpx.AsyncClient, db_session
) -> None:  # type: ignore[no-untyped-def]
    async with client:
        existing = await make_user(client, "linked")
        db_session.add(
            OAuthIdentity(provider="github", subject="50", user_id=uuid.UUID(existing["id"]))
        )
        await db_session.commit()
        for provider, subject in (("github", 50), ("google", 51)):
            user, removed = await find_or_create_oauth_user(
                db_session, provider, _profile(subject, existing["email"])
            )
            assert not removed
            assert user.password_hash is not None


@pytest.mark.parametrize("request_kind", ["login", "refresh"])
async def test_a_login_or_refresh_during_the_first_link_gains_nothing(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, request_kind: str
) -> None:
    issue = service.issue_token_pair
    started = asyncio.Event()

    async def slow(*args, **kwargs):  # type: ignore[no-untyped-def]
        started.set()  # the password or token has been accepted, nothing is saved yet
        await asyncio.sleep(0.5)
        return await issue(*args, **kwargs)

    async with client:
        squatter = await make_user(client, "racer")
        login = {"email": squatter["email"], "password": PASSWORD}
        first = (await client.post("/api/v1/auth/login", json=login)).json()
        monkeypatch.setattr(service, "issue_token_pair", slow)
        body = login if request_kind == "login" else {"refresh_token": first["refresh_token"]}
        racing = asyncio.create_task(client.post(f"/api/v1/auth/{request_kind}", json=body))
        await started.wait()
        maker = async_sessionmaker(get_engine(), expire_on_commit=False)
        async with maker() as session:
            subject = 60 if request_kind == "login" else 61
            await find_or_create_oauth_user(
                session, "google", _profile(subject, squatter["email"])
            )
        gained = (await racing).json()

        headers = {"authorization": f"Bearer {gained['access_token']}"}
        assert (await client.get("/api/v1/me", headers=headers)).status_code == 401
        r = await client.post(
            "/api/v1/auth/refresh", json={"refresh_token": gained["refresh_token"]}
        )
        assert r.status_code == 401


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


@pytest.mark.parametrize("provider", ["github", "google"])
async def test_login_says_so_when_not_configured(
    client: httpx.AsyncClient, provider: str
) -> None:
    async with client:
        r = await client.get(f"/api/v1/auth/oauth/{provider}/login", follow_redirects=False)
    assert r.status_code == 302
    assert r.headers["location"] == "http://localhost:3000/login?error=oauth_not_configured"


@pytest.mark.parametrize("provider", ["github", "google"])
async def test_cancelling_at_the_provider_returns_to_the_login_page(
    client: httpx.AsyncClient, provider: str
) -> None:
    state, cookie = _started(provider)
    async with client:
        r = await client.get(
            f"/api/v1/auth/oauth/{provider}/callback?error=access_denied&state={state}",
            headers=cookie,
            follow_redirects=False,
        )
    assert r.status_code == 302
    assert r.headers["location"].endswith("/login?error=oauth_failed")


async def test_google_login_redirects_with_pkce_and_state(
    google_configured: None, client: httpx.AsyncClient
) -> None:
    async with client:
        r = await client.get("/api/v1/auth/oauth/google/login", follow_redirects=False)
    assert r.status_code == 302
    url = urlsplit(r.headers["location"])
    assert (url.netloc, url.path) == ("accounts.google.com", "/o/oauth2/v2/auth")
    query = parse_qs(url.query)
    assert query["client_id"] == ["google-client-id"]
    assert query["redirect_uri"] == ["http://localhost:8000/api/v1/auth/oauth/google/callback"]
    assert query["response_type"] == ["code"]
    assert query["code_challenge_method"] == ["S256"]
    assert query["state"]


async def test_google_callback_signs_in_and_rejects_a_github_state(
    google_configured: None, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    exchange = AsyncMock(return_value="ya29_fake")
    email = f"g-{uuid.uuid4().hex[:8]}@example.com"
    monkeypatch.setattr(auth_router_module, "exchange_google_code", exchange)
    monkeypatch.setattr(
        auth_router_module, "fetch_google_profile", AsyncMock(return_value=_profile(500, email))
    )
    callback = "/api/v1/auth/oauth/google/callback?code=abc&state="
    async with client:
        state, cookie = _started("google", client="tab")
        for bad_state, headers in (
            (_started("github")[0], cookie),
            (state, {}),  # started in another browser
            (state, {"cookie": "studio-oauth-google=another"}),
        ):
            refused = await client.get(
                callback + bad_state, headers=headers, follow_redirects=False
            )
            assert refused.headers["location"].endswith("/login?error=oauth_failed")
        exchange.assert_not_awaited()

        r = await client.get(callback + state, headers=cookie, follow_redirects=False)
        assert 'studio-oauth-google=""; ' in r.headers["set-cookie"]  # used once
        fragment = parse_qs(urlsplit(r.headers["location"]).fragment)
        assert fragment["client"] == ["tab"]
        me = await client.get(
            "/api/v1/me", headers={"authorization": f"Bearer {fragment['access_token'][0]}"}
        )
    assert me.json()["email"] == email
    exchange.assert_awaited_once_with(
        "abc", "http://localhost:8000/api/v1/auth/oauth/google/callback", "v"
    )


@pytest.mark.parametrize(
    ("origin", "name", "secure"),
    [
        ("http://localhost:8000", "studio-oauth-google", False),
        ("https://app.example.com", "__Host-studio-oauth-google", True),
    ],
)
async def test_the_cookie_matches_the_challenge_sent_to_google(
    google_configured: None,
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
    origin: str,
    name: str,
    secure: bool,
) -> None:
    monkeypatch.setattr(get_settings(), "api_base_url", origin)
    async with client:
        r = await client.get(
            "/api/v1/auth/oauth/google/login?client=tab", follow_redirects=False
        )
    query = parse_qs(urlsplit(r.headers["location"]).query)
    cookie = SimpleCookie(r.headers["set-cookie"])[name]
    assert query["code_challenge"] == [pkce_challenge(cookie.value)]
    assert verify_oauth_state("google", query["state"][0], cookie.value) == "tab"
    assert cookie["httponly"] and cookie["samesite"] == "lax" and cookie["path"] == "/"
    assert bool(cookie["secure"]) is secure


async def test_one_account_keeps_both_links_when_an_email_changes(db_session) -> None:  # type: ignore[no-untyped-def]
    first = await _sign_in(db_session, "github", _profile(10, "both@example.com"))
    second = await _sign_in(db_session, "google", _profile(11, "both@example.com"))
    assert first.id == second.id
    assert await _links(db_session, first.id) == {("github", "10"), ("google", "11")}

    for provider, subject in (("github", 10), ("google", 11)):
        again = await _sign_in(
            db_session, provider, _profile(subject, "moved@example.com")
        )
        assert again.id == first.id
    assert await db_session.scalar(select(User.id).where(User.email == "moved@example.com")) is None


async def test_simultaneous_first_sign_ins_make_one_account(_database: None) -> None:
    maker = async_sessionmaker(get_engine(), expire_on_commit=False)

    async def sign_in(provider: str, subject: int) -> uuid.UUID:
        async with maker() as session:
            profile = _profile(subject, "race@example.com")
            return (await _sign_in(session, provider, profile)).id

    ids = await asyncio.gather(
        sign_in("github", 20), sign_in("github", 20), sign_in("google", 21), sign_in("google", 21)
    )
    assert len(set(ids)) == 1
    async with maker() as session:
        assert await _links(session, ids[0]) == {("github", "20"), ("google", "21")}


async def test_a_deleted_account_cannot_sign_in(db_session) -> None:  # type: ignore[no-untyped-def]
    user = await _sign_in(db_session, "google", _profile(30, "gone@example.com"))
    user.deleted_at = datetime.now(UTC)
    await db_session.commit()
    for subject in (30, 31):  # its own link, and another account with its email
        with pytest.raises(ApiError) as refused:
            await _sign_in(
                db_session, "google", _profile(subject, "gone@example.com")
            )
        assert refused.value.code == "auth.oauth_failed"


async def test_migration_keeps_existing_links_both_ways() -> None:
    cfg = Config(str(API_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(API_DIR / "migrations"))
    cfg.set_main_option("sqlalchemy.url", TEST_DB_URL)
    a, b, c = (uuid.uuid4() for _ in range(3))

    async def run(sql: str, **params: object) -> list[tuple[object, ...]]:
        async with get_engine().begin() as connection:
            result = await connection.execute(text(sql), params)
            rows = [tuple(row) for row in result] if result.returns_rows else []
        await dispose_engine()
        return rows

    await asyncio.to_thread(command.downgrade, cfg, "e5b2f08a6c31")
    try:
        # a and b hold the same GitHub id, which the old columns allowed.
        for user_id, subject, day in ((a, "900", 1), (b, "900", 2), (c, None, 3)):
            await run(
                "INSERT INTO users (id, email, name, oauth_provider, oauth_subject, created_at) "
                "VALUES (:id, :email, 'x', :provider, :subject, :at)",
                id=user_id,
                email=f"{user_id}@example.com",
                provider="github" if subject else None,
                subject=subject,
                at=datetime(2026, 1, day, tzinfo=UTC),
            )
    finally:
        await asyncio.to_thread(command.upgrade, cfg, "head")
    mine = "SELECT user_id, provider, subject FROM oauth_identities WHERE user_id = ANY(:ids)"
    assert await run(mine, ids=[a, b, c]) == [(a, "github", "900")]

    await asyncio.to_thread(command.downgrade, cfg, "e5b2f08a6c31")
    try:
        old = "SELECT oauth_provider, oauth_subject FROM users WHERE id = :id"
        assert await run(old, id=a) == [("github", "900")]
        assert await run(old, id=b) == [(None, None)]
    finally:
        await asyncio.to_thread(command.upgrade, cfg, "head")
        await run("DELETE FROM users WHERE id = ANY(:ids)", ids=[a, b, c])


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
    state, cookie = _started("github")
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
            headers=cookie,
            follow_redirects=False,
        )
        assert r.status_code == 302
        location = r.headers["location"]
        assert location.startswith("http://localhost:3000/oauth/callback#")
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
    state, cookie = _started("github")
    monkeypatch.setattr(
        auth_router_module,
        "exchange_code_for_token",
        AsyncMock(side_effect=httpx.HTTPError("boom")),
    )

    async with client:
        r = await client.get(
            f"/api/v1/auth/oauth/github/callback?code=abc&state={state}",
            headers=cookie,
            follow_redirects=False,
        )
    assert r.status_code == 302
    assert r.headers["location"].endswith("/login?error=oauth_failed")
