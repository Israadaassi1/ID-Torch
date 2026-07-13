import asyncio
import os
from pathlib import Path

# Must be set before any studio_api import caches Settings.
TEST_DB_NAME = "studio_test"
PG_HOST = os.environ.get("STUDIO_TEST_PG_HOST", "localhost")
PG_PORT = os.environ.get("STUDIO_TEST_PG_PORT", "5433")
TEST_DB_URL = f"postgresql+asyncpg://studio:studio@{PG_HOST}:{PG_PORT}/{TEST_DB_NAME}"
ADMIN_DSN = f"postgresql://studio:studio@{PG_HOST}:{PG_PORT}/postgres"
os.environ["STUDIO_DATABASE_URL"] = TEST_DB_URL
os.environ["STUDIO_CELERY_EAGER"] = "true"
os.environ["STUDIO_RATE_LIMIT_ENABLED"] = "false"  # dedicated tests re-enable it

import asyncpg  # noqa: E402
import httpx  # noqa: E402
import pytest  # noqa: E402
from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402

from studio_api.db import dispose_engine  # noqa: E402
from studio_api.main import create_app  # noqa: E402

API_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session", autouse=True)
def _database() -> None:
    """Recreate the test database and apply migrations (validates them too)."""

    async def recreate() -> None:
        conn = await asyncpg.connect(ADMIN_DSN)
        try:
            await conn.execute(f"DROP DATABASE IF EXISTS {TEST_DB_NAME} WITH (FORCE)")
            await conn.execute(f"CREATE DATABASE {TEST_DB_NAME}")
        finally:
            await conn.close()

    asyncio.run(recreate())

    cfg = Config(str(API_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(API_DIR / "migrations"))
    cfg.set_main_option("sqlalchemy.url", TEST_DB_URL)
    command.upgrade(cfg, "head")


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
