"""Liveness and readiness endpoints.

- /health        : process is up (no dependencies touched)
- /health/ready  : dependencies reachable (Postgres, Redis)
"""

import redis.asyncio as aioredis
from fastapi import APIRouter
from pydantic import BaseModel
from sqlalchemy import text

from studio_api import __version__
from studio_api.db import get_engine
from studio_api.settings import get_settings

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: str
    version: str


class ReadyResponse(BaseModel):
    status: str
    checks: dict[str, str]


@router.get("/health")
async def health() -> HealthResponse:
    return HealthResponse(status="ok", version=__version__)


@router.get("/health/ready")
async def ready() -> ReadyResponse:
    checks: dict[str, str] = {}

    try:
        engine = get_engine()
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        checks["postgres"] = "ok"
    except Exception as exc:  # noqa: BLE001 — readiness reports, never raises
        checks["postgres"] = f"error: {type(exc).__name__}"

    try:
        client: aioredis.Redis = aioredis.from_url(get_settings().redis_url)
        try:
            await client.ping()
            checks["redis"] = "ok"
        finally:
            await client.aclose()
    except Exception as exc:  # noqa: BLE001
        checks["redis"] = f"error: {type(exc).__name__}"

    status = "ok" if all(v == "ok" for v in checks.values()) else "degraded"
    return ReadyResponse(status=status, checks=checks)
