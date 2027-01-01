import asyncio
import os
import warnings
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

# Must be set before any studio_api import caches Settings.
TEST_DB_NAME = "studio_test"
PG_HOST = os.environ.get("STUDIO_TEST_PG_HOST", "localhost")
PG_PORT = os.environ.get("STUDIO_TEST_PG_PORT", "5433")
TEST_DB_URL = f"postgresql+asyncpg://studio:studio@{PG_HOST}:{PG_PORT}/{TEST_DB_NAME}"
ADMIN_DSN = f"postgresql://studio:studio@{PG_HOST}:{PG_PORT}/postgres"
os.environ["STUDIO_DATABASE_URL"] = TEST_DB_URL
os.environ["STUDIO_CELERY_EAGER"] = "true"
os.environ["STUDIO_RATE_LIMIT_ENABLED"] = "false"  # dedicated tests re-enable it
# Tests never reach a real outside service or the developer's data, whatever the
# shell or apps/api/.env says. Assigned, not setdefault: an environment variable
# beats .env, and these beat the shell. A test that needs one of them sets it
# with monkeypatch. STUDIO_DATABASE_URL is replaced above.
os.environ.update(
    {
        "STUDIO_ANTHROPIC_API_KEY": "",
        "STUDIO_SMTP_HOST": "",
        "STUDIO_SMTP_USER": "",
        "STUDIO_SMTP_PASSWORD": "",
        "STUDIO_GITHUB_CLIENT_ID": "",
        "STUDIO_GITHUB_CLIENT_SECRET": "",
        "STUDIO_GOOGLE_CLIENT_ID": "",
        "STUDIO_GOOGLE_CLIENT_SECRET": "",
        "STUDIO_SENTRY_DSN": "",
        "STUDIO_OTEL_EXPORTER_ENDPOINT": "",
        "STUDIO_SANDBOX_MODE": "subprocess",  # container tests opt in themselves
        # The dev MinIO credentials (compose and CI use the same ones).
        "STUDIO_S3_ACCESS_KEY": "studio",
        "STUDIO_S3_SECRET_KEY": "studio-secret",
        "STUDIO_S3_PUBLIC_ENDPOINT": "",
    }
)


def _test_redis_url(url: str) -> str:
    """Keep a URL that names a db other than 0; otherwise use db 15 on that host."""
    parts = urlsplit(url)
    if parts.scheme not in ("redis", "rediss"):
        return "redis://localhost:6379/15"
    query = dict(parse_qsl(parts.query))
    db = query.pop("db", parts.path.strip("/"))  # redis-py lets ?db= beat the path
    number = int(db) if db.isdecimal() and int(db) != 0 else 15
    return urlunsplit(parts._replace(path=f"/{number}", query=urlencode(query)))


def _test_s3_endpoint(url: str) -> str:
    """Only a local MinIO (or the compose service); anything else is replaced."""
    local = ("localhost", "127.0.0.1", "::1", "minio")
    return url if urlsplit(url).hostname in local else "http://localhost:9000"


os.environ["STUDIO_REDIS_URL"] = _test_redis_url(os.environ.get("STUDIO_REDIS_URL", ""))
os.environ["STUDIO_S3_ENDPOINT"] = _test_s3_endpoint(os.environ.get("STUDIO_S3_ENDPOINT", ""))

import asyncpg  # noqa: E402
import httpx  # noqa: E402
import pytest  # noqa: E402
from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from botocore.exceptions import BotoCoreError  # noqa: E402

from studio_api.db import dispose_engine  # noqa: E402
from studio_api.main import create_app  # noqa: E402
from studio_api.storage.service import ensure_buckets  # noqa: E402

API_DIR = Path(__file__).resolve().parent.parent


# Shared test job handlers. Registered here (conftest is imported for every test
# session) so any test can enqueue these kinds regardless of collection order —
# previously they lived only in test_jobs.py, so tests that ran without it (e.g.
# test_realtime alone) failed with "Unknown job kind".
from studio_api.jobs.runtime import (  # noqa: E402
    JobCancelled,
    JobContext,
    job_handler,
)


@job_handler("analysis.t_ok")
async def _test_ok_handler(ctx: JobContext) -> None:
    await ctx.report_progress(0.5)


@job_handler("analysis.t_fail")
async def _test_fail_handler(ctx: JobContext) -> None:
    raise ValueError("boom")


@job_handler("analysis.t_cancels")
async def _test_cancels_handler(ctx: JobContext) -> None:
    raise JobCancelled()


# Opt-in escape hatch for running the pure (non-DB) tests without Postgres.
# This fixture is session-scoped AND autouse, so an unreachable database used
# to error *every* test in the suite, including the hundreds that never touch
# it — which meant no one could run a single unit test without standing up
# Docker first. With this set, a missing database is a warning instead, and
# the DB-backed tests fail on their own first query rather than at setup.
# Deliberately opt-in: CI does not set it, so a database outage there still
# fails immediately and unmistakably, exactly as before.
ALLOW_NO_DB = os.environ.get("STUDIO_TEST_ALLOW_NO_DB", "").lower() in ("1", "true", "yes")


@pytest.fixture(scope="session", autouse=True)
def _database() -> None:
    """Recreate the test database, apply migrations (validates them too) and
    create the storage buckets, which a new MinIO does not have."""

    async def recreate() -> None:
        conn = await asyncpg.connect(ADMIN_DSN)
        try:
            await conn.execute(f"DROP DATABASE IF EXISTS {TEST_DB_NAME} WITH (FORCE)")
            await conn.execute(f"CREATE DATABASE {TEST_DB_NAME}")
        finally:
            await conn.close()

    try:
        asyncio.run(recreate())
    except OSError as exc:
        if not ALLOW_NO_DB:
            raise
        warnings.warn(
            f"Test database at {PG_HOST}:{PG_PORT} is unreachable ({exc}); "
            "STUDIO_TEST_ALLOW_NO_DB is set, so only the pure tests will pass.",
            stacklevel=1,
        )
        return

    cfg = Config(str(API_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(API_DIR / "migrations"))
    cfg.set_main_option("sqlalchemy.url", TEST_DB_URL)
    command.upgrade(cfg, "head")

    try:
        asyncio.run(ensure_buckets())
    except BotoCoreError as exc:
        if not ALLOW_NO_DB:
            raise
        warnings.warn(
            f"Object storage is unreachable ({exc}); tests that store files will fail.",
            stacklevel=1,
        )


@pytest.fixture(autouse=True)
async def _fresh_engine():  # type: ignore[no-untyped-def]
    """Dispose the cached engine after each test.

    pytest-asyncio gives every test its own event loop; asyncpg connections
    are loop-bound, so a pooled connection from a previous test's loop would
    fail. Disposing forces a fresh pool per test.
    """
    yield
    await dispose_engine()


@pytest.fixture
def client() -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=create_app())
    return httpx.AsyncClient(transport=transport, base_url="http://test")


@pytest.fixture
async def db_session():  # type: ignore[no-untyped-def]
    from sqlalchemy.ext.asyncio import async_sessionmaker

    from studio_api.db import get_engine

    maker = async_sessionmaker(get_engine(), expire_on_commit=False)
    async with maker() as session:
        yield session
