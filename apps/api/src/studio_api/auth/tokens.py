"""Access-token (JWT) minting and verification."""

import base64
import hashlib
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


def pkce_challenge(code_verifier: str) -> str:
    """RFC 7636, S256 method."""
    digest = hashlib.sha256(code_verifier.encode()).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


def mint_oauth_state(provider: str, code_challenge: str, client: str = "") -> str:
    """A signed, short-lived, stateless CSRF token for the OAuth redirect
    round-trip (docs/08-security.md §3: 'state verified'). It names the PKCE
    challenge, whose verifier is in a cookie, so only the browser that started
    the sign-in can finish it. `client` is the web app's own proof of the same,
    handed back to it with the tokens."""
    now = datetime.now(UTC)
    payload = {
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(seconds=OAUTH_STATE_TTL_SECONDS)).timestamp()),
        "typ": "oauth_state",
        "provider": provider,
        "challenge": code_challenge,
        "client": client,
    }
    settings = get_settings()
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def verify_oauth_state(provider: str, state: str, code_verifier: str) -> str:
    """Returns the state's `client`, or raises ApiError if the state is invalid,
    expired, for another provider, or from another browser."""
    settings = get_settings()
    try:
        payload = jwt.decode(
            state,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
            # No iat check: a clock stepped back a second would refuse our own new tokens.
            options={"require": ["exp", "typ", "provider", "challenge"], "verify_iat": False},
        )
    except jwt.ExpiredSignatureError as exc:
        raise ApiError("auth.oauth_state_expired", "OAuth sign-in took too long.", 401) from exc
    except jwt.InvalidTokenError as exc:
        raise ApiError("auth.oauth_state_invalid", "Invalid OAuth state.", 401) from exc
    if (
        payload["typ"] != "oauth_state"
        or payload["provider"] != provider
        or payload["challenge"] != pkce_challenge(code_verifier)
    ):
        raise ApiError("auth.oauth_state_invalid", "Invalid OAuth state.", 401)
    return str(payload.get("client", ""))
