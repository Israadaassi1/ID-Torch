"""Access-token (JWT) minting and verification."""

import uuid
from datetime import UTC, datetime, timedelta

import jwt

from studio_api.errors import ApiError
from studio_api.settings import get_settings


def mint_access_token(user_id: uuid.UUID) -> tuple[str, int]:
    """Returns (token, expires_in_seconds)."""
    settings = get_settings()
    now = datetime.now(UTC)
    ttl = settings.access_token_ttl_seconds
    payload = {
        "sub": str(user_id),
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(seconds=ttl)).timestamp()),
        "typ": "access",
    }
    token = jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)
    return token, ttl


def verify_access_token(token: str) -> uuid.UUID:
    """Returns the user id or raises an ApiError with a stable code."""
    settings = get_settings()
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["sub", "exp"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise ApiError("auth.token_expired", "Access token has expired.", status=401) from exc
    except jwt.InvalidTokenError as exc:
        raise ApiError("auth.invalid_token", "Access token is invalid.", status=401) from exc
    if payload.get("typ") != "access":
        raise ApiError("auth.invalid_token", "Wrong token type.", status=401)
    return uuid.UUID(payload["sub"])
