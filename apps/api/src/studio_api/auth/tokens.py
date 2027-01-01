"""Access-token (JWT) minting and verification."""

import secrets
import uuid
from datetime import UTC, datetime, timedelta

import jwt

from studio_api.errors import ApiError
from studio_api.settings import get_settings

OAUTH_STATE_TTL_SECONDS = 10 * 60


def mint_access_token(user_id: uuid.UUID, epoch: int) -> tuple[str, int]:
    """Returns (token, expires_in_seconds)."""
    settings = get_settings()
    now = datetime.now(UTC)
    ttl = settings.access_token_ttl_seconds
    payload = {
        "sub": str(user_id),
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(seconds=ttl)).timestamp()),
        "typ": "access",
        "epoch": epoch,
    }
    token = jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)
    return token, ttl


def verify_access_token(token: str) -> tuple[uuid.UUID, int]:
    """Returns the user id and the session epoch, or raises an ApiError with a
    stable code. The caller compares the epoch with the user's (auth/deps.py)."""
    settings = get_settings()
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
            # No iat check: a clock stepped back a second would refuse our own new tokens.
            options={"require": ["sub", "exp"], "verify_iat": False},
        )
    except jwt.ExpiredSignatureError as exc:
        raise ApiError("auth.token_expired", "Access token has expired.", status=401) from exc
    except jwt.InvalidTokenError as exc:
        raise ApiError("auth.invalid_token", "Access token is invalid.", status=401) from exc
    if payload.get("typ") != "access":
        raise ApiError("auth.invalid_token", "Wrong token type.", status=401)
    return uuid.UUID(payload["sub"]), payload.get("epoch", 0)  # older tokens have none


def mint_oauth_state(provider: str, code_verifier: str) -> str:
    """A signed, short-lived, stateless CSRF token for the OAuth redirect
    round-trip (docs/08-security.md §3: 'state verified'). Carries the PKCE
    code_verifier too, so nothing needs server-side storage (Redis, a DB
    row) between the redirect to the provider and its callback — the state
    value itself, once signed, is the only thing that has to survive the
    round trip unmodified, and a JWT already does that."""
    now = datetime.now(UTC)
    payload = {
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(seconds=OAUTH_STATE_TTL_SECONDS)).timestamp()),
        "typ": "oauth_state",
        "provider": provider,
        "verifier": code_verifier,
        "nonce": secrets.token_urlsafe(8),  # avoids two states ever being byte-identical
    }
    settings = get_settings()
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def verify_oauth_state(provider: str, state: str) -> str:
    """Returns the PKCE code_verifier, or raises ApiError on an invalid,
    expired, or provider-mismatched state."""
    settings = get_settings()
    try:
        payload = jwt.decode(
            state,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
            # No iat check: a clock stepped back a second would refuse our own new tokens.
            options={"require": ["exp", "typ", "provider", "verifier"], "verify_iat": False},
        )
    except jwt.ExpiredSignatureError as exc:
        raise ApiError("auth.oauth_state_expired", "OAuth sign-in took too long.", 401) from exc
    except jwt.InvalidTokenError as exc:
        raise ApiError("auth.oauth_state_invalid", "Invalid OAuth state.", 401) from exc
    if payload.get("typ") != "oauth_state" or payload.get("provider") != provider:
        raise ApiError("auth.oauth_state_invalid", "Invalid OAuth state.", 401)
    verifier = payload["verifier"]
    assert isinstance(verifier, str)
    return verifier
