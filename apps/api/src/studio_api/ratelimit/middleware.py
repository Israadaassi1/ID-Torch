"""Route-class rate limiting middleware.

Classes:
  session — /api/v1/auth/refresh and /logout: per refresh token, with a high
            per-IP ceiling. Every page load refreshes, and the token is a long
            random secret, so there is nothing to guess.
  auth    — the rest of /api/v1/auth/*, per-IP, tight (credential stuffing
            defense): login, register, OAuth
  api     — everything else, per-user (verified JWT) or per-IP fallback

Exempt: health endpoints, docs/openapi, the websocket upgrade.
"""

import hashlib
import json

from fastapi import Request, Response
from fastapi.responses import JSONResponse

from studio_api.auth.tokens import verify_access_token
from studio_api.ratelimit.service import RateDecision, check_rate_limit
from studio_api.settings import Settings, get_settings

EXEMPT_PREFIXES = ("/api/v1/health", "/api/v1/openapi.json", "/docs", "/api/v1/ws")
SESSION_PATHS = ("/api/v1/auth/refresh", "/api/v1/auth/logout")


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _identity(request: Request) -> str:
    """Verified user id when a valid bearer token is present, else IP."""
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        try:
            return f"u:{verify_access_token(header[7:].strip())[0]}"
        except Exception:  # noqa: BLE001 — invalid token falls back to IP identity
            pass
    return f"ip:{_client_ip(request)}"


async def _token_hash(request: Request) -> str | None:
    """Digest of the body's refresh token; the token itself is never stored."""
    try:
        token = json.loads(await request.body())["refresh_token"]
        return hashlib.sha256(token.encode()).hexdigest()
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return None  # the route answers 422; the IP ceiling still counted it


async def _check_session(request: Request, settings: Settings) -> RateDecision:
    decision = await check_rate_limit(
        "session-ip", _client_ip(request), settings.rate_limit_session_ip_per_minute
    )
    if not decision.allowed or (digest := await _token_hash(request)) is None:
        return decision
    return await check_rate_limit("session-token", digest, settings.rate_limit_auth_per_minute)


async def rate_limit_request(request: Request) -> Response | None:
    """Returns a 429 response when over limit, None to proceed."""
    settings = get_settings()
    if not settings.rate_limit_enabled:
        return None
    path = request.url.path
    if not path.startswith("/api/") or path.startswith(EXEMPT_PREFIXES):
        return None

    if path in SESSION_PATHS:
        decision = await _check_session(request, settings)
    elif path.startswith("/api/v1/auth/"):
        decision = await check_rate_limit(
            "auth", f"ip:{_client_ip(request)}", settings.rate_limit_auth_per_minute
        )
    else:
        decision = await check_rate_limit(
            "api", _identity(request), settings.rate_limit_api_per_minute
        )
    if decision.allowed:
        return None
    return JSONResponse(
        status_code=429,
        content={
            "error": {
                "code": "rate.limited",
                "message": "Too many requests. Slow down and retry.",
                "details": {"retry_after_seconds": decision.retry_after_seconds},
            }
        },
        headers={"Retry-After": str(decision.retry_after_seconds)},
    )
