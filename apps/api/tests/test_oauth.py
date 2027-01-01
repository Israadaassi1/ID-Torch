"""GitHub and Google sign-in (FR-1.1). Pure logic and mocked httpx — no DB, no real
network calls, no Postgres required."""

import base64
import hashlib
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import jwt
import pytest

from studio_api.auth.oauth import (
    _select_verified_email,
    build_authorize_url,
    exchange_code_for_token,
    exchange_google_code,
    fetch_github_profile,
    fetch_google_profile,
    generate_pkce_pair,
)
from studio_api.auth.tokens import mint_oauth_state, pkce_challenge, verify_oauth_state
from studio_api.errors import ApiError


@pytest.fixture
def github_settings(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    monkeypatch.setenv("STUDIO_GITHUB_CLIENT_ID", "test-client-id")
    monkeypatch.setenv("STUDIO_GITHUB_CLIENT_SECRET", "test-client-secret")
    from studio_api.settings import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class TestGeneratePkcePair:
    def test_verifier_length_is_within_rfc_7636_bounds(self) -> None:
        verifier, _ = generate_pkce_pair()
        assert 43 <= len(verifier) <= 128

    def test_challenge_is_the_s256_hash_of_the_verifier(self) -> None:
        verifier, challenge = generate_pkce_pair()
        expected = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
        expected_str = expected.rstrip(b"=").decode()
        assert challenge == expected_str

    def test_two_calls_produce_different_verifiers(self) -> None:
        v1, _ = generate_pkce_pair()
        v2, _ = generate_pkce_pair()
        assert v1 != v2


class TestBuildAuthorizeUrl:
    def test_includes_pkce_and_state_params(self, github_settings: None) -> None:
        url = build_authorize_url("https://api.example.com/callback", "state123", "challenge456")
        assert url.startswith("https://github.com/login/oauth/authorize?")
        assert "client_id=test-client-id" in url
        assert "state=state123" in url
        assert "code_challenge=challenge456" in url
        assert "code_challenge_method=S256" in url


class TestOauthState:
    def test_returns_the_client_to_the_browser_with_the_verifier(self) -> None:
        state = mint_oauth_state("github", pkce_challenge("my-verifier"), "tab")
        assert verify_oauth_state("github", state, "my-verifier") == "tab"

    @pytest.mark.parametrize("verifier", ["", "another"])
    def test_rejects_another_browser(self, verifier: str) -> None:
        state = mint_oauth_state("github", pkce_challenge("my-verifier"))
        with pytest.raises(ApiError) as exc:
            verify_oauth_state("github", state, verifier)
        assert exc.value.code == "auth.oauth_state_invalid"

    def test_does_not_reveal_the_verifier(self) -> None:
        state = mint_oauth_state("github", pkce_challenge("my-verifier"))
        claims = jwt.decode(state, options={"verify_signature": False})
        assert "my-verifier" not in claims.values()

    def test_rejects_a_state_minted_for_a_different_provider(self) -> None:
        state = mint_oauth_state("google", pkce_challenge("my-verifier"))
        with pytest.raises(ApiError) as exc:
            verify_oauth_state("github", state, "my-verifier")
        assert exc.value.code == "auth.oauth_state_invalid"

    def test_rejects_garbage(self) -> None:
        with pytest.raises(ApiError) as exc:
            verify_oauth_state("github", "not-a-real-token", "my-verifier")
        assert exc.value.code == "auth.oauth_state_invalid"


class TestSelectVerifiedEmail:
    def test_prefers_the_public_primary_email_when_present(self) -> None:
        assert _select_verified_email("public@example.com", []) == "public@example.com"

    def test_falls_back_to_the_verified_primary_from_the_emails_list(self) -> None:
        emails = [
            {"email": "old@example.com", "primary": False, "verified": True},
            {"email": "new@example.com", "primary": True, "verified": True},
        ]
        assert _select_verified_email(None, emails) == "new@example.com"

    def test_falls_back_further_to_any_verified_email_if_no_primary(self) -> None:
        emails = [{"email": "secondary@example.com", "primary": False, "verified": True}]
        assert _select_verified_email(None, emails) == "secondary@example.com"

    def test_an_unverified_primary_is_not_used(self) -> None:
        emails = [{"email": "unverified@example.com", "primary": True, "verified": False}]
        assert _select_verified_email(None, emails) is None

    def test_no_emails_at_all_is_none(self) -> None:
        assert _select_verified_email(None, []) is None


class _FakeResponse:
    def __init__(self, json_body: dict[str, Any] | list[Any], status_code: int = 200) -> None:
        self._json = json_body
        self.status_code = status_code

    def json(self) -> Any:
        return self._json

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            import httpx

            raise httpx.HTTPStatusError("error", request=MagicMock(), response=MagicMock())


class _FakeAsyncClient:
    def __init__(self, responses: dict[str, _FakeResponse]) -> None:
        self._responses = responses

    async def __aenter__(self) -> "_FakeAsyncClient":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def post(self, url: str, **_kwargs: Any) -> _FakeResponse:
        return self._responses[url]

    async def get(self, url: str, **_kwargs: Any) -> _FakeResponse:
        return self._responses[url]


class TestExchangeCodeForToken:
    async def test_returns_the_access_token(
        self, github_settings: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from studio_api.auth import oauth as oauth_module

        fake = _FakeAsyncClient(
            {oauth_module.TOKEN_URL: _FakeResponse({"access_token": "gho_abc123"})}
        )
        monkeypatch.setattr("studio_api.auth.oauth.httpx.AsyncClient", lambda **_kw: fake)

        token = await exchange_code_for_token("code", "https://cb", "verifier")
        assert token == "gho_abc123"

    async def test_raises_when_github_returns_no_access_token(
        self, github_settings: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from studio_api.auth import oauth as oauth_module

        fake = _FakeAsyncClient(
            {oauth_module.TOKEN_URL: _FakeResponse({"error": "bad_verification_code"})}
        )
        monkeypatch.setattr("studio_api.auth.oauth.httpx.AsyncClient", lambda **_kw: fake)

        with pytest.raises(ApiError) as exc:
            await exchange_code_for_token("code", "https://cb", "verifier")
        assert exc.value.code == "auth.oauth_failed"


class TestFetchGithubProfile:
    async def test_uses_the_public_email_without_a_second_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from studio_api.auth import oauth as oauth_module

        fake = _FakeAsyncClient(
            {
                oauth_module.USER_URL: _FakeResponse(
                    {"id": 42, "login": "ada", "name": "Ada L.", "avatar_url": "a.png",
                     "email": "ada@example.com"}
                ),
            }
        )
        monkeypatch.setattr("studio_api.auth.oauth.httpx.AsyncClient", lambda **_kw: fake)
        fake.get = AsyncMock(wraps=fake.get)  # type: ignore[method-assign]

        profile = await fetch_github_profile("token")
        assert profile == {
            "id": "42",
            "name": "Ada L.",
            "avatar_url": "a.png",
            "email": "ada@example.com",
        }
        fake.get.assert_awaited_once()  # only /user, no /user/emails fallback

    async def test_falls_back_to_the_emails_endpoint_when_private(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from studio_api.auth import oauth as oauth_module

        fake = _FakeAsyncClient(
            {
                oauth_module.USER_URL: _FakeResponse(
                    {"id": 7, "login": "grace", "name": None, "avatar_url": None, "email": None}
                ),
                oauth_module.EMAILS_URL: _FakeResponse(
                    [{"email": "grace@example.com", "primary": True, "verified": True}]
                ),
            }
        )
        monkeypatch.setattr("studio_api.auth.oauth.httpx.AsyncClient", lambda **_kw: fake)

        profile = await fetch_github_profile("token")
        assert profile["email"] == "grace@example.com"
        assert profile["name"] == "grace"  # falls back to login when name is null

    async def test_raises_when_no_verified_email_exists(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from studio_api.auth import oauth as oauth_module

        fake = _FakeAsyncClient(
            {
                oauth_module.USER_URL: _FakeResponse(
                    {"id": 7, "login": "grace", "name": None, "avatar_url": None, "email": None}
                ),
                oauth_module.EMAILS_URL: _FakeResponse(
                    [{"email": "grace@example.com", "primary": True, "verified": False}]
                ),
            }
        )
        monkeypatch.setattr("studio_api.auth.oauth.httpx.AsyncClient", lambda **_kw: fake)

        with pytest.raises(ApiError) as exc:
            await fetch_github_profile("token")
        assert exc.value.code == "auth.oauth_email_unverified"


class TestGoogle:
    async def test_exchanges_the_code(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from studio_api.auth import oauth as oauth_module

        fake = _FakeAsyncClient(
            {oauth_module.GOOGLE_TOKEN_URL: _FakeResponse({"access_token": "ya29"})}
        )
        post = AsyncMock(wraps=fake.post)
        fake.post = post  # type: ignore[method-assign]
        monkeypatch.setattr("studio_api.auth.oauth.httpx.AsyncClient", lambda **_kw: fake)

        assert await exchange_google_code("code", "https://cb", "verifier") == "ya29"
        form = post.await_args.kwargs["data"]
        assert form["grant_type"] == "authorization_code"
        assert form["code_verifier"] == "verifier"

    async def test_reads_the_profile(self, monkeypatch: pytest.MonkeyPatch) -> None:
        profile = await self._fetch(monkeypatch, email_verified=True)
        assert profile == {
            "id": "1098",
            "name": "Ada L.",
            "avatar_url": "https://p/a.png",
            "email": "ada@example.com",
        }

    @pytest.mark.parametrize("claims", [{"email_verified": False}, {}])
    async def test_refuses_an_unverified_email(
        self, monkeypatch: pytest.MonkeyPatch, claims: dict[str, Any]
    ) -> None:
        with pytest.raises(ApiError) as exc:
            await self._fetch(monkeypatch, **claims)
        assert exc.value.code == "auth.oauth_email_unverified"

    async def _fetch(self, monkeypatch: pytest.MonkeyPatch, **claims: Any) -> dict[str, Any]:
        from studio_api.auth import oauth as oauth_module

        body = {
            "sub": "1098", "name": "Ada L.", "picture": "https://p/a.png",
            "email": "Ada@example.com",
        } | claims
        fake = _FakeAsyncClient({oauth_module.GOOGLE_USERINFO_URL: _FakeResponse(body)})
        monkeypatch.setattr("studio_api.auth.oauth.httpx.AsyncClient", lambda **_kw: fake)
        return await fetch_google_profile("token")
