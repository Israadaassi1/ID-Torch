"""Daily Postgres backups to object storage (R1.4, NFR-3).

`pg_dump`'s custom format (`-Fc`) is used, not plain SQL — it's compressed
and restorable selectively via `pg_restore`. See `scripts/restore_db.py`
for the paired restore path and docs/10-devops-deployment.md for the
restore-rehearsal runbook; both read the backup key format defined here.

This is trusted ops tooling, not user code, so it deliberately does NOT go
through `sandbox_runner.resolve_launch` — that seam exists to isolate
untrusted code, and `sandbox_env.child_env()`'s credential-stripping would
drop the very database password `pg_dump` needs (via `PGPASSWORD`).
"""

import asyncio
import logging
import os
import subprocess
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlsplit

from studio_api.settings import get_settings
from studio_api.storage import service as storage

logger = logging.getLogger("studio.backups")

RETENTION_DAYS = 30
BACKUP_PREFIX = "db/"
TIMESTAMP_FORMAT = "%Y%m%dT%H%M%SZ"
PG_DUMP_TIMEOUT_SECONDS = 600


class PgConnInfo(NamedTuple):
    host: str
    port: int
    user: str
    password: str
    dbname: str


def parse_database_url(url: str) -> PgConnInfo:
    """Pulls the connection params `pg_dump` needs out of the app's own
    SQLAlchemy URL (`postgresql+asyncpg://user:pass@host:port/dbname`) —
    one less place a connection string has to be configured separately,
    and one that can never drift out of sync with what the app actually
    connects to."""
    parsed = urlsplit(url)
    return PgConnInfo(
        host=parsed.hostname or "localhost",
        port=parsed.port or 5432,
        user=parsed.username or "postgres",
        password=parsed.password or "",
        dbname=parsed.path.lstrip("/") or "postgres",
    )


def backup_key(now: datetime | None = None) -> str:
    now = now or datetime.now(UTC)
    return f"{BACKUP_PREFIX}backup-{now.strftime(TIMESTAMP_FORMAT)}.dump"


def key_timestamp(key: str) -> datetime | None:
    """The retention cutoff (`prune_old_backups`) reads the timestamp
    straight out of the key name rather than an object's S3 LastModified —
    simpler, and it's already unique-and-sortable by construction, so
    there's no separate piece of metadata that could disagree with it."""
    name = key.rsplit("/", 1)[-1]
    if not (name.startswith("backup-") and name.endswith(".dump")):
        return None
    raw = name[len("backup-") : -len(".dump")]
    try:
        return datetime.strptime(raw, TIMESTAMP_FORMAT).replace(tzinfo=UTC)
    except ValueError:
        return None


def run_pg_dump(conn: PgConnInfo, dest_path: Path) -> None:
    env = {"PGPASSWORD": conn.password}
    if "PATH" in os.environ:
        env["PATH"] = os.environ["PATH"]
    subprocess.run(
        [
            "pg_dump",
            "-h", conn.host,
            "-p", str(conn.port),
            "-U", conn.user,
            "-d", conn.dbname,
            "-Fc",
            "-f", str(dest_path),
        ],
        env=env, check=True, capture_output=True, text=True, timeout=PG_DUMP_TIMEOUT_SECONDS,
    )


async def run_daily_backup() -> str:
    """Dumps the app DB, uploads it to the `backups` bucket, and prunes
    anything past the retention window. Returns the uploaded key."""
    conn = parse_database_url(get_settings().database_url)
    key = backup_key()
    with tempfile.TemporaryDirectory() as tmp:
        dump_path = Path(tmp) / "backup.dump"
        await asyncio.to_thread(run_pg_dump, conn, dump_path)
        await storage.upload_file("backups", key, str(dump_path))
    pruned = await prune_old_backups()
    if pruned:
        logger.info(
            "pruned expired backups", extra={"extra_fields": {"keys": pruned, "count": len(pruned)}}
        )
    return key


async def prune_old_backups(now: datetime | None = None) -> list[str]:
    now = now or datetime.now(UTC)
    cutoff = now - timedelta(days=RETENTION_DAYS)
    keys = await storage.list_keys("backups", BACKUP_PREFIX)
    pruned: list[str] = []
    for key in keys:
        ts = key_timestamp(key)
        if ts is not None and ts < cutoff:
            await storage.delete_object("backups", key)
            pruned.append(key)
    return pruned
