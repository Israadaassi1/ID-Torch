"""Container sandbox mode against a real Docker daemon. Skipped unless
STUDIO_TEST_SANDBOX_IMAGE names a local image with a `python` in it (nothing is
pulled), so a machine or CI job without one is unaffected."""

import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest
import torch

from studio_api import sandbox_runner
from studio_api.agent import sandbox as agent_sandbox
from studio_api.deploy import build, inference
from studio_api.sandbox_runner import Launch, resolve_launch
from studio_api.settings import Settings, get_settings
from studio_api.training import executor
from test_serving import no_model_servers, serve_model  # noqa: F401 (a fixture)

IMAGE = os.environ.get("STUDIO_TEST_SANDBOX_IMAGE", "")
pytestmark = pytest.mark.skipif(not IMAGE, reason="STUDIO_TEST_SANDBOX_IMAGE is not set")

PROBE = """
import json, os, socket
from pathlib import Path

def error(fn):
    try:
        fn()
    except OSError as exc:
        return type(exc).__name__ + ":" + str(exc.errno)
    return None

def cgroup(name):
    return Path("/sys/fs/cgroup", name).read_text().strip()

status = dict(
    line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines()
)
Path("/tmp/x").write_text("ok")
Path("out.txt").write_text("from the container")
print(json.dumps({
    "passed": os.environ.get("PASSED_THROUGH"),
    "secret": os.environ.get("STUDIO_JWT_SECRET"),
    "home": os.environ["HOME"],
    "mpl": os.environ["MPLCONFIGDIR"],
    "uid": os.getuid(),
    "rootfs": error(lambda: Path("/etc/x").write_text("no")),
    "network": error(lambda: socket.create_connection(("1.1.1.1", 53), timeout=3)),
    "interfaces": [name for _, name in socket.if_nameindex()],
    "cap_eff": status["CapEff"].strip(),
    "no_new_privs": status["NoNewPrivs"].strip(),
    "memory": cgroup("memory.max"),
    "swap": cgroup("memory.swap.max"),
    "pids": cgroup("pids.max"),
}))
"""

SLEEP = "import time\nopen('started', 'w').close()\ntime.sleep(120)\n"


@pytest.fixture(autouse=True)
def container_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(sandbox_mode="container", sandbox_image=IMAGE)
    monkeypatch.setattr(sandbox_runner, "get_settings", lambda: settings)


def _launch(workspace: Path, source: str, env: dict[str, str] | None = None) -> Launch:
    (workspace / "script.py").write_text(source, encoding="utf-8")
    return resolve_launch(workspace, [sys.executable, "script.py"], env)


def _exists(name: str | None) -> bool:
    assert name is not None
    listed = subprocess.run(
        ["docker", "ps", "-a", "-q", "--filter", f"name={name}"],
        capture_output=True, text=True, check=True,
    )
    return bool(listed.stdout.strip())


def test_the_container_is_isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STUDIO_JWT_SECRET", "must-not-leak")
    launch = _launch(tmp_path, PROBE, {"PASSED_THROUGH": "a value=with spaces"})
    proc = sandbox_runner.run(launch, timeout=60)
    assert proc.returncode == 0, proc.stderr
    seen = json.loads(proc.stdout)

    assert seen["passed"] == "a value=with spaces"
    assert seen["secret"] is None
    assert (seen["home"], seen["mpl"]) == ("/tmp", "/tmp/matplotlib")
    assert seen["uid"] != 0
    assert seen["rootfs"] == "OSError:30"  # EROFS
    assert seen["network"] is not None
    assert seen["interfaces"] == ["lo"]
    assert int(seen["cap_eff"], 16) == 0
    assert seen["no_new_privs"] == "1"
    assert seen["memory"] == str(2 * 1024**3)
    assert seen["swap"] == "0"
    assert seen["pids"] == "512"
    assert (tmp_path / "out.txt").read_text() == "from the container"
    assert not _exists(launch.container_name)


def test_timeout_removes_the_container(tmp_path: Path) -> None:
    launch = _launch(tmp_path, SLEEP)
    with pytest.raises(subprocess.TimeoutExpired):
        sandbox_runner.run(launch, timeout=8)
    assert (tmp_path / "started").exists()  # it was running, not merely slow to start
    assert not _exists(launch.container_name)


async def test_stop_removes_the_container(tmp_path: Path) -> None:
    launch = _launch(tmp_path, SLEEP)
    process = await asyncio.create_subprocess_exec(*launch.argv, env=launch.env())
    deadline = time.monotonic() + 60
    while not (tmp_path / "started").exists():
        assert time.monotonic() < deadline, "container never started"
        await asyncio.sleep(0.2)
    assert _exists(launch.container_name)
    await sandbox_runner.stop(process, launch)
    assert process.returncode is not None
    assert not _exists(launch.container_name)


async def test_agent_snippets_run_in_the_container() -> None:
    result = await agent_sandbox.run_sandboxed(
        "import os\nprint(INPUTS['n'] + 1, os.getcwd())", {"n": 1}
    )
    assert (result.ok, result.stdout) == (True, "2 /workspace\n"), result.stderr


def test_a_missing_image_is_reported_as_such(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(sandbox_mode="container", sandbox_image="studio-no-such-image:none")
    monkeypatch.setattr(sandbox_runner, "get_settings", lambda: settings)
    launch = _launch(tmp_path, "print(1)")
    with pytest.raises(sandbox_runner.SandboxUnavailable, match="studio-no-such-image"):
        sandbox_runner.run(launch, timeout=60)


def test_links_made_inside_a_real_container_are_rejected(tmp_path: Path) -> None:
    workspace, trusted = tmp_path / "workspace", tmp_path / "trusted"
    workspace.mkdir()
    trusted.mkdir()
    launch = _launch(
        workspace,
        "import os\n"
        "os.symlink('/proc/self/environ', 'result.json')\n"
        "os.symlink('/etc', 'outputs')\n",
    )
    proc = sandbox_runner.run(launch, timeout=60)
    assert proc.returncode == 0, proc.stderr
    for relative in ("result.json", "outputs/hostname"):
        with pytest.raises(sandbox_runner.UnsafeWorkspaceFile):
            sandbox_runner.read_output(workspace, relative)
        with pytest.raises(sandbox_runner.UnsafeWorkspaceFile):
            sandbox_runner.copy_output(workspace, relative, trusted)
    shutil.rmtree(workspace)  # what TemporaryDirectory cleanup does
    assert not workspace.exists()


# The trainer's own cleanup, with its database calls stubbed.


class _Session:
    async def __aenter__(self) -> "_Session":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def scalar(self, *args: object) -> int:
        return 0


class _Job:
    """Cancels, or fails, only once the trainer is running in its container."""

    def __init__(self, workspace: Path, failure: Exception | None) -> None:
        self.workspace, self.failure = workspace, failure
        self.was_running = False

    async def is_cancelled(self) -> bool:
        if not (self.workspace / "started").exists():
            return False
        self.was_running = _exists("studio-sandbox-")
        if self.failure is not None:
            raise self.failure
        return True


async def _nothing(*args: object) -> int:
    return 0


@pytest.mark.parametrize(
    "failure", [None, ConnectionError("database went away")], ids=["cancel", "exception"]
)
async def test_the_trainer_leaves_no_container(
    failure: Exception | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("_set_status", "_append_log", "_ingest_metrics"):
        monkeypatch.setattr(executor, name, _nothing)
    (tmp_path / "train.py").write_text(SLEEP, encoding="utf-8")
    job = _Job(tmp_path, failure)
    run = executor._run_and_stream(job, _Session, uuid.uuid4(), tmp_path)  # type: ignore[arg-type]
    if failure is None:
        assert await asyncio.wait_for(run, 60) == "cancelled"
    else:
        with pytest.raises(ConnectionError):
            await asyncio.wait_for(run, 60)
    assert job.was_running
    assert not _exists("studio-sandbox-")


# The export path without torch: a stand-in export.py through build._run_export.


async def test_export_runs_in_the_container(tmp_path: Path) -> None:
    (tmp_path / "export.py").write_text(
        "import json, os, sys\n"
        "report = {'ok': True, 'workspace': sys.argv[1], 'cwd': os.getcwd()}\n"
        "print('STUDIO_EXPORT_REPORT ' + json.dumps(report))\n",
        encoding="utf-8",
    )
    report, stderr = await build._run_export(tmp_path)
    assert report == {"ok": True, "workspace": ".", "cwd": "/workspace"}, stderr


async def test_export_timeout_fails_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(export_timeout_seconds=8)
    monkeypatch.setattr(build, "get_settings", lambda: settings)
    (tmp_path / "export.py").write_text(SLEEP, encoding="utf-8")
    report, stderr = await build._run_export(tmp_path)
    assert report is None
    assert stderr == "export timed out after 8s"
    assert (tmp_path / "started").exists()
    assert not _exists("studio-sandbox-")  # no leftovers from any launch


class _FromFile(torch.nn.Module):
    """An endpoint model that opens a file when asked to predict."""

    def __init__(self, path: str, write: bool) -> None:
        super().__init__()
        self.path, self.write = path, write

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        data = torch.from_file(self.path, self.write, 4, dtype=torch.uint8)
        if self.write:
            data.fill_(33)
        return data.float().unsqueeze(0) + x


async def test_a_served_model_cannot_reach_files_outside_its_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(get_settings(), "serving_start_timeout_seconds", 120)
    secret = tmp_path / "secret.txt"
    secret.write_text("keep me")

    async def ask(path: str, write: bool = False) -> list[float]:
        serve_model(monkeypatch, _FromFile(path, write))
        result = await inference.predict(uuid.uuid4(), "k", [0.0, 0.0, 0.0, 0.0])
        return list(result["output"][0])

    # It does open files: its own workspace's.
    assert await ask("model.ts") == list(map(float, b"PK\x03\x04"))  # a zip
    for path, write in (
        (secret.as_posix(), False),
        (secret.as_posix(), True),
        ("/app/apps/api/src/studio_api/main.py", True),  # the image's own source
        ("/etc/passwd", True),
    ):
        with pytest.raises(inference.ModelFailed):
            await ask(path, write)
    assert secret.read_text() == "keep me"
