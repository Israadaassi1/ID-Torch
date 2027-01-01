"""get_current_user's dispatch between JWT and API-key auth (FR-1.5).

Pure — authenticate_api_key/verify_access_token/session.scalar are all
monkeypatched or mocked, so this exercises the actual dispatch logic (which
credential type wins, what gets recorded on the session, which error each
failure mode raises) without a DB or a real signed token."""

import uuid
from typing import cast
from unittest.mock import AsyncMock

import pytest
from fastapi import Request

from studio_api.auth import deps as auth_deps
from studio_api.errors import ApiError
from studio_api.models import User
from studio_api.projects.scope import key_project


class FakeRequest:
    def __init__(self, auth_header: str | None) -> None:
        self.headers = {"authorization": auth_header} if auth_header is not None else {}
        self.scope: dict[str, object] = {}


def _req(auth_header: str | None) -> Request:
    # A duck-typed double, not a real Request — get_current_user only ever
    # touches .headers and .scope, both of which this satisfies.
    return cast(Request, FakeRequest(auth_header))


def _user() -> User:
    return User(id=uuid.uuid4(), email="a@example.com", name="A", session_epoch=0)


async def test_missing_header_is_rejected() -> None:
    with pytest.raises(ApiError) as exc:
        await auth_deps.get_current_user(_req(None), AsyncMock())
    assert exc.value.code == "auth.missing_token"


async def test_a_non_bearer_header_is_rejected() -> None:
    with pytest.raises(ApiError) as exc:
        await auth_deps.get_current_user(_req("Basic xyz"), AsyncMock())
    assert exc.value.code == "auth.missing_token"


async def test_an_api_key_prefixed_token_resolves_via_authenticate_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user = _user()
    project_id = uuid.uuid4()
    authenticate = AsyncMock(return_value=(user, project_id))
    verify = AsyncMock()
    monkeypatch.setattr(auth_deps, "authenticate_api_key", authenticate)
    monkeypatch.setattr(auth_deps, "verify_access_token", verify)

    request = FakeRequest("Bearer psa_abc123")
    session = AsyncMock()
    session.info = {}
    result = await auth_deps.get_current_user(cast(Request, request), session)

    assert result is user
    assert key_project(session) == project_id
    authenticate.assert_awaited_once_with(session, "psa_abc123")
    verify.assert_not_called()


async def test_an_invalid_or_revoked_api_key_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(auth_deps, "authenticate_api_key", AsyncMock(return_value=None))

    with pytest.raises(ApiError) as exc:
        await auth_deps.get_current_user(_req("Bearer psa_bad"), AsyncMock())
    assert exc.value.code == "auth.invalid_token"
    assert exc.value.status == 401


async def test_a_plain_bearer_token_goes_through_the_jwt_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user = _user()
    authenticate = AsyncMock()
    monkeypatch.setattr(auth_deps, "authenticate_api_key", authenticate)
    monkeypatch.setattr(auth_deps, "verify_access_token", lambda token: (user.id, 0))

    session = AsyncMock()
    session.info = {}
    session.scalar = AsyncMock(return_value=user)
    request = FakeRequest("Bearer a.jwt.token")

    result = await auth_deps.get_current_user(cast(Request, request), session)

    assert result is user
    assert key_project(session) is None
    authenticate.assert_not_called()


async def test_a_jwt_for_a_gone_user_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(auth_deps, "verify_access_token", lambda token: (uuid.uuid4(), 0))
    session = AsyncMock()
    session.scalar = AsyncMock(return_value=None)

    with pytest.raises(ApiError) as exc:
        await auth_deps.get_current_user(_req("Bearer a.jwt.token"), session)
    assert exc.value.code == "auth.invalid_token"


async def test_a_jwt_from_an_ended_session_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    user = _user()
    user.session_epoch = 1
    monkeypatch.setattr(auth_deps, "verify_access_token", lambda token: (user.id, 0))
    session = AsyncMock()
    session.scalar = AsyncMock(return_value=user)

    with pytest.raises(ApiError) as exc:
        await auth_deps.get_current_user(_req("Bearer a.jwt.token"), session)
    assert exc.value.status == 401
