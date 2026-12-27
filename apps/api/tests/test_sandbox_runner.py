"""Pure unit tests for the sandbox launch seam (R1.1) — no subprocess, no
DB; just argv/cwd construction for both modes."""

import sys
from pathlib import Path

import pytest

from studio_api import sandbox_runner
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
