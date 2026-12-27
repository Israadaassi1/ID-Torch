"""Daily DB backup logic (R1.4, NFR-3) — the parts testable without a real
Postgres/pg_dump: URL parsing, key naming/parsing, and retention pruning
(with the storage client mocked). `run_pg_dump`/`run_daily_backup`
themselves need a real `pg_dump` binary and a live DB; not exercised here.
Also covers how scripts/restore_db.py reads pg_restore's exit status."""

import importlib.util
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest

from studio_api.backups.service import (
    BACKUP_PREFIX,
    PgConnInfo,
    backup_key,
    key_timestamp,
    parse_database_url,
    prune_old_backups,
)


def test_parse_database_url_extracts_pg_dump_params() -> None:
    conn = parse_database_url("postgresql+asyncpg://studio:s3cret@db-host:5433/studio")
    assert conn == PgConnInfo(
        host="db-host", port=5433, user="studio", password="s3cret", dbname="studio"
    )


def test_parse_database_url_falls_back_sanely_when_pieces_are_missing() -> None:
    conn = parse_database_url("postgresql+asyncpg://@localhost/")
    assert conn.host == "localhost"
    assert conn.port == 5432
    assert conn.user == "postgres"
    assert conn.password == ""
    assert conn.dbname == "postgres"


def test_backup_key_is_prefixed_and_sorts_chronologically() -> None:
    earlier = backup_key(datetime(2026, 10, 1, 3, 0, 0, tzinfo=UTC))
    later = backup_key(datetime(2026, 10, 12, 3, 0, 0, tzinfo=UTC))
    assert earlier.startswith(BACKUP_PREFIX)
    assert later.startswith(BACKUP_PREFIX)
    assert earlier < later  # lexicographic sort == chronological sort


def test_key_timestamp_round_trips_with_backup_key() -> None:
    now = datetime(2026, 10, 12, 3, 30, 0, tzinfo=UTC)
    assert key_timestamp(backup_key(now)) == now


@pytest.mark.parametrize("key", ["db/not-a-backup.txt", "db/backup-garbage.dump"])
def test_key_timestamp_returns_none_for_anything_unrecognized(key: str) -> None:
    assert key_timestamp(key) is None


async def test_prune_old_backups_deletes_only_what_is_past_retention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime(2026, 10, 12, tzinfo=UTC)
    old_key = backup_key(datetime(2026, 9, 1, tzinfo=UTC))  # 41 days old
    recent_key = backup_key(datetime(2026, 10, 10, tzinfo=UTC))  # 2 days old

    async def fake_list_keys(bucket: str, prefix: str) -> list[str]:
        assert bucket == "backups"
        assert prefix == BACKUP_PREFIX
        return [old_key, recent_key]

    deleted: list[str] = []

    async def fake_delete_object(bucket: str, key: str) -> None:
        assert bucket == "backups"
        deleted.append(key)

    import studio_api.backups.service as backups_service

    monkeypatch.setattr(backups_service.storage, "list_keys", fake_list_keys)
    monkeypatch.setattr(backups_service.storage, "delete_object", fake_delete_object)

    pruned = await prune_old_backups(now=now)
    assert pruned == [old_key]
    assert deleted == [old_key]


async def test_prune_old_backups_ignores_unparseable_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A key that doesn't match this module's own naming convention (e.g.
    something a human dropped in the bucket by hand) is left alone rather
    than crashing the prune or being guessed at."""
    async def fake_list_keys(bucket: str, prefix: str) -> list[str]:
        return ["db/README.txt"]

    async def fake_delete_object(bucket: str, key: str) -> None:
        raise AssertionError("must never delete an unparseable key")

    import studio_api.backups.service as backups_service

    monkeypatch.setattr(backups_service.storage, "list_keys", fake_list_keys)
    monkeypatch.setattr(backups_service.storage, "delete_object", fake_delete_object)

    assert await prune_old_backups() == []


_spec = importlib.util.spec_from_file_location(
    "restore_db", Path(__file__).parents[1] / "scripts" / "restore_db.py"
)
assert _spec is not None and _spec.loader is not None
restore_db = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(restore_db)

_TIMEOUT_ERROR = (
    "pg_restore: error: could not execute query: ERROR:  "
    'unrecognized configuration parameter "transaction_timeout"\n'
    "Command was: SET transaction_timeout = 0;\n"
)
_OTHER_ERROR = (
    'pg_restore: error: could not execute query: ERROR:  relation "users" already exists\n'
    "Command was: CREATE TABLE public.users ();\n"
)


def _restore(monkeypatch: pytest.MonkeyPatch, returncode: int, stderr: str) -> bool:
    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert cmd[0] == "pg_restore"
        return subprocess.CompletedProcess(cmd, returncode, "", stderr)

    monkeypatch.setattr(restore_db.subprocess, "run", fake_run)
    conn = PgConnInfo(host="h", port=5432, user="u", password="p", dbname="d")
    return restore_db._run_pg_restore(conn, Path("x.dump"))


def test_restore_tolerates_only_the_transaction_timeout_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    stderr = _TIMEOUT_ERROR + "pg_restore: warning: errors ignored on restore: 1\n"
    assert _restore(monkeypatch, 1, stderr) is True
    assert "ignored one harmless error" in capsys.readouterr().out


@pytest.mark.parametrize(
    "stderr",
    [
        _TIMEOUT_ERROR + _OTHER_ERROR + "pg_restore: warning: errors ignored on restore: 2\n",
        _OTHER_ERROR + "pg_restore: warning: errors ignored on restore: 1\n",
        _TIMEOUT_ERROR,  # no summary: pg_restore stopped early
    ],
)
def test_restore_fails_loudly_on_any_other_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], stderr: str
) -> None:
    assert _restore(monkeypatch, 1, stderr) is False
    assert stderr in capsys.readouterr().err


def test_restore_clean_run_succeeds_silently(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _restore(monkeypatch, 0, "") is True
    assert capsys.readouterr().out == ""
