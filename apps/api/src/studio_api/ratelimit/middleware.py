"""Route-class rate limiting middleware.

Classes:
  auth  — /api/v1/auth/*      per-IP, tight (credential stuffing defense)
  api   — everything else     per-user (verified JWT) or per-IP fallback

Exempt: health endpoints, docs/openapi, the websocket upgrade.
"""

from fastapi import Request, Response
from fastapi.responses import JSONResponse

from studio_api.auth.tokens import verify_access_token
from studio_api.ratelimit.service import check_rate_limit
from studio_api.settings import get_settings

EXEMPT_PREFIXES = ("/api/v1/health", "/api/v1/openapi.json", "/docs", "/api/v1/ws")


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _identity(request: Request) -> str:
    """Verified user id when a valid bearer token is present, else IP."""
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        try:
            return f"u:{verify_access_token(header[7:].strip())}"
        except Exception:  # noqa: BLE001 — invalid token falls back to IP identity
            pass
    return f"ip:{_client_ip(request)}"


async def rate_limit_request(request: Request) -> Response | None:
    """Returns a 429 response when over limit, None to proceed."""
    settings = get_settings()
    if not settings.rate_limit_enabled:
        return None
    path = request.url.path
    if not path.startswith("/api/") or path.startswith(EXEMPT_PREFIXES):
        return None

    if path.startswith("/api/v1/auth/"):
        scope, identifier, limit = "auth", f"ip:{_client_ip(request)}", (
            settings.rate_limit_auth_per_minute
        )
    else:
        scope, identifier, limit = "api", _identity(request), (
            settings.rate_limit_api_per_minute
        )

    decision = await check_rate_limit(scope, identifier, limit)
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
