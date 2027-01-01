import asyncio
import hashlib
import uuid
from datetime import UTC, datetime, timedelta

import httpx
import jwt
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.auth import service, tokens
from studio_api.errors import ApiError
from studio_api.models import AuditLog, RefreshToken
from studio_api.settings import get_settings


def unique_email() -> str:
    return f"user-{uuid.uuid4().hex[:10]}@example.com"


PASSWORD = "s3cret-passw0rd!"


async def register(
    client: httpx.AsyncClient, email: str, password: str = PASSWORD
) -> httpx.Response:
    return await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password, "name": "Test User"},
    )


async def login(
    client: httpx.AsyncClient, email: str, password: str = PASSWORD
) -> httpx.Response:
    return await client.post("/api/v1/auth/login", json={"email": email, "password": password})


async def test_register_login_me_flow(client: httpx.AsyncClient) -> None:
    email = unique_email()
    async with client:
        r = await register(client, email)
        assert r.status_code == 201, r.text
        assert r.json()["email"] == email

        r = await login(client, email)
        assert r.status_code == 200, r.text
        tokens = r.json()
        assert tokens["token_type"] == "bearer"
        assert tokens["expires_in"] == 900
        assert tokens["refresh_token"].startswith("psr_")

        r = await client.get(
            "/api/v1/me", headers={"authorization": f"Bearer {tokens['access_token']}"}
        )
        assert r.status_code == 200
        assert r.json()["email"] == email


async def test_email_is_normalized_and_duplicates_conflict(client: httpx.AsyncClient) -> None:
    email = unique_email()
    async with client:
        assert (await register(client, email)).status_code == 201
        r = await register(client, email.upper())
        assert r.status_code == 409
        assert r.json()["error"]["code"] == "resource.conflict"
        # Login with different casing still works.
        assert (await login(client, email.upper())).status_code == 200


async def test_login_wrong_password_is_401(client: httpx.AsyncClient) -> None:
    email = unique_email()
    async with client:
        await register(client, email)
        r = await login(client, email, password="wrong-password-123")
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "auth.invalid_credentials"


async def test_me_requires_valid_token(client: httpx.AsyncClient) -> None:
    async with client:
        r = await client.get("/api/v1/me")
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "auth.missing_token"

        r = await client.get("/api/v1/me", headers={"authorization": "Bearer garbage"})
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "auth.invalid_token"


async def test_refresh_rotation_and_reuse_detection(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    email = unique_email()
    async with client:
        await register(client, email)
        first = (await login(client, email)).json()

        # Rotate: old refresh yields a new pair.
        r = await client.post(
            "/api/v1/auth/refresh", json={"refresh_token": first["refresh_token"]}
        )
        assert r.status_code == 200, r.text
        second = r.json()
        assert second["refresh_token"] != first["refresh_token"]

        # Reusing the ORIGINAL (now rotated) token after the grace is theft →
        # family revoked.
        await _age(db_session, first["refresh_token"], seconds=11)
        r = await client.post(
            "/api/v1/auth/refresh", json={"refresh_token": first["refresh_token"]}
        )
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "auth.refresh_reused"

        # The descendant token from the same family is dead too.
        r = await client.post(
            "/api/v1/auth/refresh", json={"refresh_token": second["refresh_token"]}
        )
        assert r.status_code == 401


async def test_logout_revokes_refresh(client: httpx.AsyncClient) -> None:
    email = unique_email()
    async with client:
        await register(client, email)
        tokens = (await login(client, email)).json()

        r = await client.post(
            "/api/v1/auth/logout", json={"refresh_token": tokens["refresh_token"]}
        )
        assert r.status_code == 204

        r = await client.post(
            "/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]}
        )
        assert r.status_code == 401


async def test_update_me(client: httpx.AsyncClient) -> None:
    email = unique_email()
    async with client:
        await register(client, email)
        tokens = (await login(client, email)).json()
        headers = {"authorization": f"Bearer {tokens['access_token']}"}

        r = await client.patch(
            "/api/v1/me", json={"name": "Renamed", "learning_mode_default": True}, headers=headers
        )
        assert r.status_code == 200
        body = r.json()
        assert body["name"] == "Renamed"
        assert body["learning_mode_default"] is True


# --- Grace for a just-rotated token --------------------------------------------


async def _row(session: AsyncSession, token: str) -> RefreshToken:
    digest = hashlib.sha256(token.encode()).hexdigest()
    query = select(RefreshToken).where(RefreshToken.token_hash == digest)
    return (await session.scalars(query.execution_options(populate_existing=True))).one()


async def _age(session: AsyncSession, token: str, *, seconds: int) -> datetime:
    """As if the token had been revoked that long ago."""
    row = await _row(session, token)
    row.revoked_at = revoked_at = datetime.now(UTC) - timedelta(seconds=seconds)
    await session.commit()
    return revoked_at


async def _live(session: AsyncSession, token: str) -> list[str]:
    """Token hashes of the family's unrevoked rows."""
    family = (await _row(session, token)).family_id
    rows = await session.scalars(
        select(RefreshToken.token_hash).where(
            RefreshToken.family_id == family, RefreshToken.revoked_at.is_(None)
        )
    )
    return list(rows.all())


async def _signed_in(client: httpx.AsyncClient) -> str:
    email = unique_email()
    await register(client, email)
    return str((await login(client, email)).json()["refresh_token"])


async def _refresh(client: httpx.AsyncClient, token: str) -> httpx.Response:
    return await client.post("/api/v1/auth/refresh", json={"refresh_token": token})


async def test_a_just_rotated_token_works_again_and_leaves_one_live_token(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        first = await _signed_in(client)
        second = (await _refresh(client, first)).json()["refresh_token"]
        revoked_at = await _age(db_session, first, seconds=8)

        r = await _refresh(client, first)
        assert r.status_code == 200, r.text
        third = r.json()["refresh_token"]

        assert await _live(db_session, first) == [hashlib.sha256(third.encode()).hexdigest()]
        # The window still counts from the first revocation.
        row = await _row(db_session, first)
        assert row.revoked_at == revoked_at
        audits = await db_session.scalars(
            select(AuditLog.action).where(AuditLog.actor_id == row.user_id)
        )
        assert "auth.refresh_grace_used" in audits.all()

        # The superseded child has a window of its own; after it, it is theft.
        await _age(db_session, second, seconds=11)
        r = await _refresh(client, second)
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "auth.refresh_reused"
        assert (await _refresh(client, third)).status_code == 401


@pytest.mark.parametrize("spoiled_by", ["age", "expiry"])
async def test_the_grace_ends_with_the_window_and_the_tokens_expiry(
    client: httpx.AsyncClient, db_session: AsyncSession, spoiled_by: str
) -> None:
    async with client:
        first = await _signed_in(client)
        second = (await _refresh(client, first)).json()["refresh_token"]
        if spoiled_by == "age":
            await _age(db_session, first, seconds=11)
        else:
            row = await _row(db_session, first)
            row.expires_at = datetime.now(UTC) - timedelta(seconds=1)
            await db_session.commit()

        r = await _refresh(client, first)
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "auth.refresh_reused"
        assert (await _refresh(client, second)).status_code == 401


async def test_logout_leaves_nothing_for_the_grace_to_revive(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        first = await _signed_in(client)
        second = (await _refresh(client, first)).json()["refresh_token"]
        # Logging out with the older token ends the family all the same.
        for token in (first, "psr_unknown"):
            r = await client.post("/api/v1/auth/logout", json={"refresh_token": token})
            assert r.status_code == 204

        assert await _live(db_session, first) == []
        for token in (first, second):
            assert (await _refresh(client, token)).status_code == 401


def _slow_issue(monkeypatch: pytest.MonkeyPatch) -> None:
    """Holds a rotation open between its decision and its commit, so that a
    second request is certain to arrive in the middle of it."""
    issue = service.issue_token_pair

    async def slow(*args: object, **kwargs: object) -> tuple[str, str, int]:
        await asyncio.sleep(0.5)
        return await issue(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(service, "issue_token_pair", slow)


@pytest.mark.parametrize(("grace", "statuses"), [(10, [200, 200]), (0, [200, 401])])
async def test_concurrent_refreshes_of_one_token(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    grace: int,
    statuses: list[int],
) -> None:
    monkeypatch.setattr(get_settings(), "refresh_reuse_grace_seconds", grace)
    async with client:
        first = await _signed_in(client)
        _slow_issue(monkeypatch)

        answers = await asyncio.gather(_refresh(client, first), _refresh(client, first))

        assert sorted(r.status_code for r in answers) == statuses
        # With the grace one child survives; without it the reuse kills both.
        assert len(await _live(db_session, first)) == (1 if grace else 0)


async def test_no_grace_when_it_is_set_to_zero(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(get_settings(), "refresh_reuse_grace_seconds", 0)
    async with client:
        first = await _signed_in(client)
        second = (await _refresh(client, first)).json()["refresh_token"]

        r = await _refresh(client, first)
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "auth.refresh_reused"
        assert (await _refresh(client, second)).status_code == 401


# --- A clock that stepped back -----------------------------------------------


def _signed(*, issued_in: int, lives: int, **claims: str) -> str:
    """A token of ours, stamped `issued_in` seconds from now."""
    settings = get_settings()
    now = int(datetime.now(UTC).timestamp())
    payload = {"iat": now + issued_in, "exp": now + issued_in + lives, **claims}
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def test_an_access_token_stamped_slightly_ahead_is_accepted() -> None:
    user_id = uuid.uuid4()
    token = _signed(issued_in=5, lives=900, sub=str(user_id), typ="access")
    assert tokens.verify_access_token(token) == (user_id, 0)  # no epoch: an older token


CHALLENGE = tokens.pkce_challenge("v")


def test_an_oauth_state_stamped_slightly_ahead_is_accepted() -> None:
    state = _signed(
        issued_in=5, lives=600, typ="oauth_state", provider="github", challenge=CHALLENGE
    )
    assert tokens.verify_oauth_state("github", state, "v") == ""


def test_expired_tokens_are_still_refused() -> None:
    access = _signed(issued_in=-10, lives=9, sub=str(uuid.uuid4()), typ="access")
    with pytest.raises(ApiError) as refused:
        tokens.verify_access_token(access)
    assert refused.value.code == "auth.token_expired"
    state = _signed(
        issued_in=-10, lives=9, typ="oauth_state", provider="github", challenge=CHALLENGE
    )
    with pytest.raises(ApiError) as refused:
        tokens.verify_oauth_state("github", state, "v")
    assert refused.value.code == "auth.oauth_state_expired"
