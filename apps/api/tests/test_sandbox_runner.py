"""Pure unit tests for the sandbox launch seam (R1.1) — no subprocess, no
DB; just argv/cwd construction for both modes."""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

from studio_api import sandbox_broker, sandbox_client, sandbox_runner
from studio_api.jobs import celery_app
from studio_api.sandbox_runner import resolve_launch
from studio_api.settings import Settings


def _patch_settings(monkeypatch: pytest.MonkeyPatch, **overrides: object) -> None:
    settings = Settings(**overrides)  # type: ignore[arg-type]
    monkeypatch.setattr(sandbox_runner, "get_settings", lambda: settings)
    # These tests only build argv, so they must not depend on docker being installed.
    monkeypatch.setattr(sandbox_runner.shutil, "which", lambda _: "docker")
    # ...nor, as a root user, chown the made-up workspaces they pass.
    monkeypatch.setattr(sandbox_runner.os, "chown", lambda *a, **k: None, raising=False)


def test_subprocess_mode_is_the_default_and_passes_argv_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_settings(monkeypatch)  # default Settings(): sandbox_mode="subprocess"
    workspace = Path("/tmp/ws")
    launch = resolve_launch(workspace, [sys.executable, "train.py"], {"FOO": "bar"})
    assert launch.argv == [sys.executable, "train.py"]
    assert launch.cwd == str(workspace)
    assert launch.extra_env == {"FOO": "bar"}


def test_subprocess_mode_does_not_mutate_the_caller_argv_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller that builds argv once and reuses it across calls must not
    see it silently change out from under it."""
    _patch_settings(monkeypatch)
    original = [sys.executable, "snippet.py"]
    launch = resolve_launch(Path("/tmp/ws"), original)
    launch.argv.append("mutated")
    assert original == [sys.executable, "snippet.py"]


def test_container_mode_wraps_in_docker_run_with_isolation_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_settings(
        monkeypatch, sandbox_mode="container", sandbox_image="studio-runtime:test",
        sandbox_memory_limit="4g", sandbox_cpu_limit="3",
    )
    workspace = Path("/tmp/ws")
    launch = resolve_launch(workspace, [sys.executable, "train.py"], {"PYTHONUNBUFFERED": "1"})

    name = launch.container_name
    assert name is not None and name.startswith("studio-sandbox-")
    user = launch.argv[launch.argv.index("--user") + 1]
    assert user.split(":")[0] != "0"
    env = [launch.argv[i + 1] for i, part in enumerate(launch.argv) if part == "-e"]
    assert "PYTHONUNBUFFERED=1" in env
    assert "HOME=/tmp" in env

    head = launch.argv[: launch.argv.index("-e")]
    assert head == [
        "docker", "run", "--rm",
        "--name", name,
        "--pull", "never",
        "--network", "none",
        "--memory", "4g",
        "--memory-swap", "4g",
        "--cpus", "3",
        "--pids-limit", "512",
        "--user", user,
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--read-only",
        "--tmpfs", "/tmp:rw,nosuid,nodev,mode=1777,size=512m",
        "-v", f"{workspace}:/workspace:rw",
        "-w", "/workspace",
    ]
    assert launch.argv[-3:] == ["studio-runtime:test", "python", "train.py"]
    # cwd=None: the image's own -w sets it, not a host-side Popen cwd (the
    # host path isn't even visible inside the container's filesystem).
    assert launch.cwd is None


def test_every_container_launch_gets_its_own_name(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_settings(monkeypatch, sandbox_mode="container")
    launches = [resolve_launch(Path("/tmp/ws"), [sys.executable, "x.py"]) for _ in range(2)]
    assert launches[0].container_name != launches[1].container_name


def test_docker_client_gets_docker_settings_but_no_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_settings(monkeypatch, sandbox_mode="container")
    monkeypatch.setenv("DOCKER_HOST", "tcp://docker.example:2375")
    monkeypatch.setenv("STUDIO_JWT_SECRET", "must-not-leak")
    env = resolve_launch(Path("/tmp/ws"), [sys.executable, "x.py"]).env()
    assert env["DOCKER_HOST"] == "tcp://docker.example:2375"
    assert "STUDIO_JWT_SECRET" not in env


@pytest.mark.parametrize(
    ("worker_uid", "expected_user", "chowned"),
    [(1000, "1000:1000", False), (0, "10001:10001", True)],
)
def test_the_container_user_can_read_the_workspace_and_is_never_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    worker_uid: int,
    expected_user: str,
    chowned: bool,
) -> None:
    _patch_settings(monkeypatch, sandbox_mode="container")
    (tmp_path / "x.py").write_text("")
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(sandbox_runner.os, "getuid", lambda: worker_uid, raising=False)
    monkeypatch.setattr(sandbox_runner.os, "getgid", lambda: worker_uid, raising=False)
    monkeypatch.setattr(
        sandbox_runner.os, "chown", lambda *a, **_: calls.append(a), raising=False
    )
    launch = resolve_launch(tmp_path, [sys.executable, "x.py"])
    assert launch.argv[launch.argv.index("--user") + 1] == expected_user
    expected = [(p, 10001, 10001) for p in (tmp_path, tmp_path / "x.py")]
    assert calls == (expected if chowned else [])


def test_container_mode_without_docker_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_settings(monkeypatch, sandbox_mode="container")
    monkeypatch.setattr(sandbox_runner.shutil, "which", lambda _: None)
    with pytest.raises(sandbox_runner.SandboxUnavailable, match="docker"):
        resolve_launch(Path("/tmp/ws"), [sys.executable, "x.py"])


def test_container_mode_swaps_only_the_host_interpreter_not_other_args(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A script argument that happens to equal sys.executable's string
    would be a bizarre coincidence, but the substitution must target the
    interpreter slot specifically, not do a blind string replace of
    anything matching elsewhere in argv."""
    _patch_settings(monkeypatch, sandbox_mode="container")
    launch = resolve_launch(Path("/tmp/ws"), [sys.executable, "-m", "some.module", "--flag"])
    assert launch.argv[-4:] == ["python", "-m", "some.module", "--flag"]


def test_container_mode_uses_the_gvisor_runtime_when_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """infra/ansible/roles/docker provisions gVisor as a named Docker
    runtime ("runsc") on hosts that ran it — an operator on such a host
    opts in via this setting to get real kernel-level isolation, not just
    Docker namespaces. Plain `docker run` (no --runtime) stays the default
    for hosts that never ran that role (e.g. a laptop's Docker Desktop)."""
    _patch_settings(monkeypatch, sandbox_mode="container", sandbox_container_runtime="runsc")
    launch = resolve_launch(Path("/tmp/ws"), [sys.executable, "x.py"])
    assert "--runtime" in launch.argv
    assert launch.argv[launch.argv.index("--runtime") + 1] == "runsc"


def test_container_mode_omits_runtime_flag_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_settings(monkeypatch, sandbox_mode="container")
    launch = resolve_launch(Path("/tmp/ws"), [sys.executable, "x.py"])
    assert "--runtime" not in launch.argv


def test_container_mode_has_no_network_and_a_read_only_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The two controls docs/02-architecture.md §4 calls out as the point
    of a real sandbox — pinned down explicitly so a future refactor that
    drops one doesn't pass silently."""
    _patch_settings(monkeypatch, sandbox_mode="container")
    launch = resolve_launch(Path("/tmp/ws"), [sys.executable, "x.py"])
    assert "--network" in launch.argv and "none" in launch.argv
    assert "--read-only" in launch.argv


def _broker_mode(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, Path]:
    """A workspace in a stand-in workspaces volume, and a stand-in socket."""
    socket_path = tmp_path / "broker.sock"
    socket_path.touch()
    workspace = tmp_path / "volume" / "tmpabc_123"
    workspace.mkdir(parents=True)
    monkeypatch.setattr(tempfile, "tempdir", str(workspace.parent))
    _patch_settings(monkeypatch, sandbox_mode="broker", sandbox_broker_socket=str(socket_path))
    return workspace, socket_path


def test_broker_mode_launches_the_client_with_the_request_in_its_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    workspace, socket_path = _broker_mode(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_JWT_SECRET", "must-not-leak")
    launch = resolve_launch(workspace, [sys.executable, "train.py"], {"FOO": "bar"})
    assert launch.argv == [sys.executable, "-I", sandbox_client.__file__]
    assert launch.cwd is None
    env = launch.env()
    assert "STUDIO_JWT_SECRET" not in env
    assert json.loads(env[sandbox_client.REQUEST_VAR]) == {
        "socket": str(socket_path),
        "op": "run",
        "name": launch.container_name,
        "workspace": "tmpabc_123",
        "argv": ["python", "train.py"],
        "env": {"FOO": "bar"},
        "stdin": False,
        "serve": False,
    }
    served = resolve_launch(workspace, [sys.executable, "serve.py"], serving=True)
    request = json.loads(served.env()[sandbox_client.REQUEST_VAR])
    assert (request["stdin"], request["serve"]) == (True, True)


@pytest.mark.parametrize("relative", ["volume", "volume/tmpabc_123/nested", "elsewhere"])
def test_broker_mode_needs_a_workspace_directly_in_the_temp_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, relative: str
) -> None:
    _broker_mode(monkeypatch, tmp_path)
    with pytest.raises(sandbox_runner.SandboxUnavailable, match="directly inside"):
        resolve_launch(tmp_path / relative, [sys.executable, "x.py"])


def test_broker_mode_without_a_socket_says_so(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    workspace, socket_path = _broker_mode(monkeypatch, tmp_path)
    socket_path.unlink()
    with pytest.raises(sandbox_runner.SandboxUnavailable, match="broker socket"):
        resolve_launch(workspace, [sys.executable, "x.py"])


@pytest.mark.parametrize(
    ("stderr", "broker_failed"),
    [
        (f"its own output\n{sandbox_client.ERROR_PREFIX}gone\n", True),
        (f"{sandbox_client.ERROR_PREFIX}printed by the code\nand more\n", False),
    ],
)
def test_a_broker_failure_is_told_apart_from_the_code_failing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stderr: str, broker_failed: bool
) -> None:
    workspace, _ = _broker_mode(monkeypatch, tmp_path)
    launch = resolve_launch(workspace, [sys.executable, "x.py"])
    done = subprocess.CompletedProcess(launch.argv, 125, "", stderr)
    monkeypatch.setattr(sandbox_runner.subprocess, "run", lambda *a, **k: done)
    if broker_failed:
        with pytest.raises(sandbox_runner.SandboxUnavailable, match="gone"):
            sandbox_runner.run(launch, timeout=1)
    else:
        assert sandbox_runner.run(launch, timeout=1) is done


def test_removing_through_an_unreachable_broker_does_not_raise(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    workspace, _ = _broker_mode(monkeypatch, tmp_path)
    sandbox_runner.remove_container(resolve_launch(workspace, [sys.executable, "x.py"]))


def test_an_unknown_sandbox_mode_is_an_error() -> None:
    with pytest.raises(ValueError, match="sandbox_mode"):
        Settings(sandbox_mode="Container")  # type: ignore[arg-type]


def test_the_broker_and_the_app_agree_on_the_defaults() -> None:
    broker = sandbox_broker.Config.from_env({"STUDIO_SANDBOX_WORKSPACES_VOLUME": "vol"})
    fields = Settings.model_fields
    assert broker.serve_memory == fields["sandbox_serve_memory_limit"].default
    assert (
        broker.socket_path, broker.image, broker.memory, broker.cpus, broker.pids,
        broker.tmp_size, broker.runtime,
    ) == tuple(
        fields[f"sandbox_{name}"].default
        for name in (
            "broker_socket", "image", "memory_limit", "cpu_limit", "pids_limit", "tmp_size",
            "container_runtime",
        )
    )


DOCKER_127 = (
    "docker: Error response from daemon: cannot access path: no such file or directory.\n"
    "Run 'docker run --help' for more information\n"
)


@pytest.mark.parametrize(
    ("mode", "returncode", "stderr", "expected"),
    [
        ("container", 127, DOCKER_127, "docker: Error response"),
        ("container", 126, "WARNING: something\n" + DOCKER_127, "docker: Error response"),
        ("broker", 127, "\n" + DOCKER_127, "docker: Error response"),
        ("broker", 125, f"partial\n{sandbox_client.ERROR_PREFIX}gone\n", "gone"),
        ("broker", 1, DOCKER_127, None),
        ("broker", 127, "python: can't open file\n", None),
        ("container", 125, f"{sandbox_client.ERROR_PREFIX}printed by the code\n", None),
        ("subprocess", 127, DOCKER_127, None),
    ],
)
def test_launch_failures_are_told_apart_from_the_code_failing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode: str,
    returncode: int,
    stderr: str,
    expected: str | None,
) -> None:
    workspace, _ = _broker_mode(monkeypatch, tmp_path)
    if mode != "broker":
        _patch_settings(monkeypatch, sandbox_mode=mode)
    launch = resolve_launch(workspace, [sys.executable, "x.py"])
    message = sandbox_runner.launch_failure(launch, returncode, stderr)
    assert message is None if expected is None else expected in (message or "")
    assert "docker run --help" not in (message or "")
    done = subprocess.CompletedProcess(launch.argv, returncode, "", stderr)
    monkeypatch.setattr(sandbox_runner.subprocess, "run", lambda *a, **k: done)
    if expected is None:
        assert sandbox_runner.run(launch, timeout=1) is done
    else:
        with pytest.raises(sandbox_runner.SandboxUnavailable, match=expected):
            sandbox_runner.run(launch, timeout=1)


def test_workspaces_are_made_in_the_configured_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, socket_path = _broker_mode(monkeypatch, tmp_path)
    root = tmp_path / "root"
    root.mkdir()
    _patch_settings(
        monkeypatch, sandbox_mode="broker", sandbox_broker_socket=str(socket_path),
        sandbox_workspace_root=str(root),
    )
    with sandbox_runner.workspace() as workspace:
        assert workspace.parent == root
        resolve_launch(workspace, [sys.executable, "x.py"])
    assert not workspace.exists()
    # The system temp directory is no longer good enough.
    with pytest.raises(sandbox_runner.SandboxUnavailable, match="WORKSPACE_ROOT"):
        resolve_launch(Path(tempfile.gettempdir(), "tmpabc"), [sys.executable, "x.py"])


def _age(path: Path) -> None:
    os.utime(path, (time.time() - 3600,) * 2, follow_symlinks=False)


@pytest.mark.skipif(sys.platform == "win32", reason="no flock: nothing is cleaned")
def test_a_starting_worker_removes_only_abandoned_workspaces(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (outside / "keep").write_text("not ours")
    _patch_settings(monkeypatch, sandbox_workspace_root=str(root))

    # A workspace whose owner was killed, with what sandboxed code can leave.
    owner = subprocess.Popen(
        [
            sys.executable, "-c",
            "import fcntl, os, sys, tempfile, time\n"
            "path = tempfile.mkdtemp(dir=sys.argv[1])\n"
            "fcntl.flock(os.open(path, os.O_RDONLY), fcntl.LOCK_SH)\n"
            "os.makedirs(path + '/a/b')\n"
            "open(path + '/a/b/data.csv', 'w').close()\n"
            "os.symlink(sys.argv[2], path + '/a/link')\n"
            "os.chmod(path + '/a/b', 0)\n"
            "os.chmod(path + '/a', 0o500)\n"
            "print(path, flush=True)\n"
            "time.sleep(60)\n",
            str(root), str(outside),
        ],
        stdout=subprocess.PIPE, text=True,
    )
    assert owner.stdout is not None
    dead = Path(owner.stdout.readline().strip())
    young = root / "young"
    young.mkdir()
    (root / "link").symlink_to(outside)
    (root / "file").write_text("")
    for path in (dead, root / "link", root / "file"):
        _age(path)

    with sandbox_runner.workspace() as live:
        _age(live)
        celery_app._clean_sandbox_workspaces()
        assert live.is_dir() and dead.is_dir()  # both owners are alive
        assert sorted(p.name for p in root.iterdir()) == sorted([live.name, dead.name, "young"])
        owner.kill()
        owner.wait()
        owner.stdout.close()
        os.utime(young)  # still too new to judge, however long this has taken
        celery_app._clean_sandbox_workspaces()
        assert sorted(p.name for p in root.iterdir()) == sorted([live.name, "young"])
    assert (outside / "keep").read_text() == "not ours"


def test_cleaning_never_raises_and_needs_a_configured_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for root in ("", str(tmp_path / "missing")):
        _patch_settings(monkeypatch, sandbox_workspace_root=root)
        sandbox_runner.clean_workspaces()


@pytest.mark.skipif(sys.platform == "win32", reason="no flock: nothing is cleaned")
def test_one_workspace_that_cannot_be_removed_does_not_stop_the_rest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    _patch_settings(monkeypatch, sandbox_workspace_root=str(root))
    deep, normal = root / "a-deep", root / "b-normal"
    normal.mkdir()
    # What sandboxed code can make: deeper than `shutil.rmtree` can recurse.
    subprocess.run(["mkdir", "-p", str(deep) + "/d" * 1500], check=True)
    for path in (deep, normal):
        _age(path)
    # `scandir` has no order: make the deep one come first.
    scandir = os.scandir

    class Sorted:
        def __init__(self, path: str) -> None:
            with scandir(path) as entries:
                self.entries = sorted(entries, key=lambda entry: entry.name)

        def __enter__(self) -> list["os.DirEntry[str]"]:
            return self.entries

        def __exit__(self, *args: object) -> None:
            return None

    try:
        with monkeypatch.context() as patched:
            patched.setattr(
                sandbox_runner.os, "scandir",
                lambda path=".": Sorted(path) if path == str(root) else scandir(path),
            )
            sandbox_runner.clean_workspaces()
        assert not normal.exists()
    finally:
        subprocess.run(["rm", "-rf", str(deep)], check=True)  # pytest could not either
