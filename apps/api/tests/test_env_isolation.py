"""conftest.py must win over a developer's shell and apps/api/.env: tests never
get a real LLM key, mail server, OAuth app, telemetry endpoint or redis db 0.

Runs in a subprocess, because by now this process has already loaded conftest."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

PROBE = """
import json, runpy, sys
runpy.run_path(sys.argv[1])
from studio_api.settings import get_settings
print(json.dumps(get_settings().model_dump()))
"""

EMPTY = (
    "anthropic_api_key",
    "smtp_host",
    "smtp_user",
    "smtp_password",
    "github_client_id",
    "github_client_secret",
    "google_client_id",
    "google_client_secret",
    "sentry_dsn",
    "otel_exporter_endpoint",
    "s3_public_endpoint",
)
REAL = {f"STUDIO_{name.upper()}": "real.example.com" for name in EMPTY} | {
    "STUDIO_S3_ENDPOINT": "https://s3.example.com",
    "STUDIO_S3_ACCESS_KEY": "real-access",
    "STUDIO_S3_SECRET_KEY": "real-secret",
    "STUDIO_SANDBOX_MODE": "container",
    "STUDIO_DATABASE_URL": "postgresql+asyncpg://real:real@db.example.com:5432/studio",
}


def _settings(tmp_path: Path, exported: dict[str, str]) -> dict[str, object]:
    """Effective settings after conftest, with `exported` in the shell and in .env."""
    (tmp_path / ".env").write_text(
        "".join(f"{key}={value}\n" for key, value in exported.items()), encoding="utf-8"
    )
    conftest = Path(__file__).with_name("conftest.py")
    proc = subprocess.run(
        [sys.executable, "-c", PROBE, str(conftest)],
        cwd=tmp_path, env={**os.environ, **exported},
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.splitlines()[-1])


def test_exported_and_dotenv_values_do_not_reach_tests(tmp_path: Path) -> None:
    seen = _settings(tmp_path, REAL | {"STUDIO_REDIS_URL": "redis://localhost:6379/0"})
    assert {name: seen[name] for name in EMPTY} == dict.fromkeys(EMPTY, "")
    assert seen["s3_endpoint"] == "http://localhost:9000"
    assert (seen["s3_access_key"], seen["s3_secret_key"]) == ("studio", "studio-secret")
    assert seen["sandbox_mode"] == "subprocess"
    assert seen["redis_url"] == "redis://localhost:6379/15"
    host = os.environ.get("STUDIO_TEST_PG_HOST", "localhost")
    port = os.environ.get("STUDIO_TEST_PG_PORT", "5433")
    assert seen["database_url"] == f"postgresql+asyncpg://studio:studio@{host}:{port}/studio_test"


@pytest.mark.parametrize(
    ("exported", "effective"),
    [
        ("redis://cache:6380", "redis://cache:6380/15"),
        ("redis://cache:6380/?db=0", "redis://cache:6380/15"),
        ("redis://localhost:6379/6", "redis://localhost:6379/6"),
    ],
)
def test_redis_db_zero_is_never_used(tmp_path: Path, exported: str, effective: str) -> None:
    assert _settings(tmp_path, {"STUDIO_REDIS_URL": exported})["redis_url"] == effective
