"""Restore a daily DB backup (R1.4, NFR-3) — the paired tool for
`studio_api/backups/service.py`'s `run_daily_backup`, and the script the
restore-rehearsal runbook (docs/10-devops-deployment.md) runs.

Defaults to the app's own configured database (STUDIO_DATABASE_URL) ONLY
when `--target-url` is omitted — pass `--target-url` pointing at a scratch
database for a rehearsal, which is the whole point of rehearsing: proving
the backup is actually restorable without touching anything live. Refuses
to run without `--yes`, since this is pg_restore --clean against a real
database.

Usage:
    python scripts/restore_db.py --latest --yes \\
        --target-url postgresql://studio:studio@localhost:5434/restore_check
    python scripts/restore_db.py --key db/backup-20261012T033000Z.dump --target-url ... --yes
"""

import argparse
import asyncio
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from studio_api.backups.service import BACKUP_PREFIX, PgConnInfo, parse_database_url
from studio_api.settings import get_settings
from studio_api.storage import service as storage


async def _latest_key() -> str | None:
    keys = await storage.list_keys("backups", BACKUP_PREFIX)
    return max(keys) if keys else None  # the timestamp format sorts lexicographically


def _run_pg_restore(conn: PgConnInfo, dump_path: Path) -> None:
    env = {"PGPASSWORD": conn.password}
    if "PATH" in os.environ:
        env["PATH"] = os.environ["PATH"]
    subprocess.run(
        [
            "pg_restore",
            "-h", conn.host,
            "-p", str(conn.port),
            "-U", conn.user,
            "-d", conn.dbname,
            "--clean",
            "--if-exists",
            str(dump_path),
        ],
        env=env, check=True, timeout=600,
    )


async def _main(args: argparse.Namespace) -> int:
    key = args.key or await _latest_key()
    if key is None:
        print("No backup found in the backups bucket.")
        return 1

    target_url = args.target_url or get_settings().database_url
    conn = parse_database_url(target_url)
    print(f"Restoring {key} into {conn.user}@{conn.host}:{conn.port}/{conn.dbname}")
    if not args.yes:
        print("Refusing to run without --yes (pg_restore --clean against a real database).")
        return 1

    with tempfile.TemporaryDirectory() as tmp:
        dump_path = Path(tmp) / "restore.dump"
        await storage.download_to("backups", key, str(dump_path))
        await asyncio.to_thread(_run_pg_restore, conn, dump_path)
    print("Restore complete.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--key", help="Exact backup key (db/backup-<timestamp>.dump)")
    group.add_argument("--latest", action="store_true", help="Restore the newest backup")
    parser.add_argument(
        "--target-url", default=None,
        help="Target Postgres URL (default: STUDIO_DATABASE_URL — pass a scratch DB to rehearse)",
    )
    parser.add_argument("--yes", action="store_true", help="Actually run the restore")
    args = parser.parse_args()
    return asyncio.run(_main(args))


if __name__ == "__main__":
    sys.exit(main())
