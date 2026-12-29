"""What sandboxed code leaves in its workspace is untrusted: the worker must
never follow a link there to a file of its own (docs/08-security.md ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â§3). No
database: the few DB calls are stubbed.

Windows may not allow creating symlinks, so those cases skip there; run this
file in a Linux container for them. Directory links use a junction on Windows."""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from studio_api import sandbox_runner
from studio_api.deploy import build
from studio_api.errors import ApiError
from studio_api.explain import predict, worker
from studio_api.models import BuildStatus
from studio_api.sandbox_runner import UnsafeWorkspaceFile, copy_output, read_output
from studio_api.settings import Settings
from studio_api.training import executor

SECRET = "the worker's own secret"


def _symlink(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except OSError as exc:
        pytest.skip(f"cannot create a symlink here: {exc}")


def _dir_link(link: Path, target: Path) -> None:
    if sys.platform == "win32":  # a junction needs no privilege
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        _symlink(link, target)


def _hardlink(link: Path, target: Path) -> None:
    try:
        os.link(target, link)
    except OSError as exc:
        pytest.skip(f"cannot create a hard link here: {exc}")


@pytest.fixture
def dirs(tmp_path: Path) -> tuple[Path, Path, Path]:
    """(workspace with an outputs/ dir, a host directory outside it, trusted dir)."""
    workspace, host, trusted = (tmp_path / n for n in ("workspace", "host", "trusted"))
    for path in (workspace / "outputs", host, trusted):
        path.mkdir(parents=True)
    (host / "secret").write_text(SECRET, encoding="utf-8")
    return workspace, host, trusted


def _plant(kind: str, workspace: Path, host: Path, relative: str) -> None:
    """Put a hostile `relative` in the workspace that leads to the host secret."""
    target = workspace / relative
    if kind == "symlink":
        _symlink(target, host / "secret")
    elif kind == "hardlink":
        _hardlink(target, host / "secret")
    elif kind == "linked-parent":
        (host / target.name).write_text(SECRET, encoding="utf-8")
        parent = target.parent
        if parent == workspace:  # no parent inside the workspace to swap
            pytest.skip("file sits at the workspace root")
        parent.rmdir()
        _dir_link(parent, host)
    elif kind == "directory":
        target.mkdir()
    elif kind == "fifo":
        if not hasattr(os, "mkfifo"):
            pytest.skip("no FIFOs on this OS")
        os.mkfifo(target)


KINDS = ["symlink", "hardlink", "linked-parent", "directory", "fifo"]


@pytest.mark.parametrize("kind", KINDS)
def test_hostile_entries_are_rejected(kind: str, dirs: tuple[Path, Path, Path]) -> None:
    workspace, host, trusted = dirs
    _plant(kind, workspace, host, "outputs/best.pt")
    with pytest.raises(UnsafeWorkspaceFile, match="outputs/best.pt"):
        read_output(workspace, "outputs/best.pt")
    with pytest.raises(UnsafeWorkspaceFile):
        copy_output(workspace, "outputs/best.pt", trusted)
    assert list(trusted.iterdir()) == []


def test_a_dangling_symlink_is_rejected_not_read_as_missing(
    dirs: tuple[Path, Path, Path],
) -> None:
    workspace, host, _ = dirs
    _symlink(workspace / "result.json", host / "nothing")
    with pytest.raises(UnsafeWorkspaceFile):
        read_output(workspace, "result.json")


def test_plain_files_are_read_and_missing_ones_are_none(dirs: tuple[Path, Path, Path]) -> None:
    workspace, _, trusted = dirs
    (workspace / "outputs" / "best.pt").write_bytes(b"weights")
    assert read_output(workspace, "outputs/best.pt") == b"weights"
    copy = copy_output(workspace, "outputs/best.pt", trusted)
    assert copy is not None and copy.parent == trusted and copy.read_bytes() == b"weights"
    assert read_output(workspace, "outputs/nope") is None
    assert read_output(workspace, "no-dir/nope") is None
    assert copy_output(workspace, "outputs/nope", trusted) is None


def test_oversized_files_are_rejected(
    dirs: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, _, trusted = dirs
    (workspace / "big").write_bytes(b"x" * 11)
    with pytest.raises(UnsafeWorkspaceFile, match="larger"):
        read_output(workspace, "big", max_bytes=10)
    settings = Settings(sandbox_max_output_bytes=10)
    monkeypatch.setattr(sandbox_runner, "get_settings", lambda: settings)
    with pytest.raises(UnsafeWorkspaceFile, match="larger"):
        copy_output(workspace, "big", trusted)


# The real callers.


class _Session:
    async def __aenter__(self) -> "_Session":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None


@pytest.fixture
def uploads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []

    def read(path: str) -> str:
        return Path(path).read_text(encoding="utf-8", errors="replace")

    async def upload_file(bucket: str, key: str, path: str) -> None:
        seen.append(read(path))

    monkeypatch.setattr(executor.storage, "upload_file", upload_file)
    return seen


@pytest.mark.parametrize(
    "name",
    ["summary.json", "best.pt", "last.pt", "optimizer.pt", "vocab.json", "audio_features.json"],
)
@pytest.mark.parametrize("kind", ["symlink", "hardlink", "linked-parent"])
async def test_training_outputs_are_not_followed_and_nothing_is_uploaded(
    kind: str, name: str, dirs: tuple[Path, Path, Path], uploads: list[str]
) -> None:
    workspace, host, _ = dirs
    _plant(kind, workspace, host, f"outputs/{name}")
    with pytest.raises(UnsafeWorkspaceFile):
        await executor._collect_outputs(_Session, None, uuid.uuid4(), workspace)  # type: ignore[arg-type]
    assert uploads == []


async def test_metrics_link_is_not_followed(dirs: tuple[Path, Path, Path]) -> None:
    workspace, host, _ = dirs
    _plant("hardlink", workspace, host, "metrics.jsonl")
    with pytest.raises(UnsafeWorkspaceFile):
        await executor._ingest_metrics(_Session, None, uuid.uuid4(), workspace, 0)  # type: ignore[arg-type]


class _Job:
    project_id = None

    async def is_cancelled(self) -> bool:
        return False


class _RunSession(_Session):
    async def scalar(self, *args: object) -> int:
        return 0


@pytest.mark.parametrize("then", ["", "time.sleep(120)"], ids=["exits", "keeps-running"])
async def test_the_trainer_is_stopped_when_its_metrics_are_rejected(
    then: str, dirs: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, host, _ = dirs

    async def nothing(*args: object) -> None:
        return None

    monkeypatch.setattr(executor, "_set_status", nothing)
    (workspace / "train.py").write_text(
        f"import os, time\nos.link({str(host / 'secret')!r}, 'metrics.jsonl')\n{then}\n",
        encoding="utf-8",
    )
    started: list[asyncio.subprocess.Process] = []
    spawn = asyncio.create_subprocess_exec

    async def record(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
        started.append(await spawn(*args, **kwargs))
        return started[-1]

    monkeypatch.setattr(executor.asyncio, "create_subprocess_exec", record)
    run = executor._run_and_stream(_Job(), _RunSession, uuid.uuid4(), workspace)  # type: ignore[arg-type]
    with pytest.raises(UnsafeWorkspaceFile):
        await asyncio.wait_for(run, 60)
    assert started[0].returncode is not None


@pytest.mark.parametrize(
    ("run_script", "error"),
    [(worker._run_explain_script, UnsafeWorkspaceFile), (predict._run_predict_script, ApiError)],
    ids=["explain", "predict"],
)
def test_result_link_is_not_followed(
    run_script: Callable[..., Any],
    error: type[Exception],
    dirs: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, host, _ = dirs
    (host / "secret").write_text(json.dumps({"leak": SECRET}), encoding="utf-8")
    _plant("hardlink", workspace, host, "result.json")
    done = subprocess.CompletedProcess([], 0, "", "")
    monkeypatch.setattr(sandbox_runner, "run", lambda *a, **k: done)
    with pytest.raises(error) as raised:
        run_script(workspace, {})
    assert SECRET not in str(raised.value)


@pytest.fixture
def export_build(monkeypatch: pytest.MonkeyPatch, uploads: list[str]) -> dict[str, Any]:
    """build._build with its database and storage stubbed. Set ["export"] to
    what the sandboxed export leaves in the workspace."""
    row = SimpleNamespace(
        deployment_id=uuid.uuid4(), registry_version_id=None, model_version_id=None,
        id=uuid.uuid4(), project_id=None, slug="m", checkpoint_key="k", ir=None,
        code_snapshot_key="s", entrypoint="model.py:Model", shape_report=None,
        status=BuildStatus.queued,
    )
    state: dict[str, Any] = {"uploads": uploads}

    class Session(_Session):
        async def get(self, *args: object) -> SimpleNamespace:
            return row

    async def nothing(*args: object) -> None:
        return None

    async def snapshot(key: str) -> dict[str, str]:
        return {}

    async def run_export(workspace: Path) -> tuple[dict[str, Any], str]:
        state["export"](workspace)
        return {"ok": True}, ""

    async def not_cancelled() -> bool:
        return False

    ctx = SimpleNamespace(is_cancelled=not_cancelled)
    monkeypatch.setattr(build, "load_snapshot", snapshot)
    monkeypatch.setattr(build.storage, "download_to", nothing)
    monkeypatch.setattr(build, "_set_build", nothing)
    monkeypatch.setattr(build, "_fail_build", nothing)
    monkeypatch.setattr(build, "_ready_and_activate", nothing)
    monkeypatch.setattr(build, "_run_export", run_export)
    state["run"] = lambda: build._build(ctx, Session, row.id)  # type: ignore[arg-type]
    return state


@pytest.mark.parametrize("name", ["model.ts", "model.onnx"])
@pytest.mark.parametrize("kind", ["symlink", "hardlink", "linked-parent"])
async def test_export_outputs_are_not_followed(
    kind: str, name: str, dirs: tuple[Path, Path, Path], export_build: dict[str, Any]
) -> None:
    _, host, _ = dirs

    def export(workspace: Path) -> None:
        if name != "model.ts" and kind != "linked-parent":
            (workspace / "outputs" / "model.ts").write_bytes(b"ts")
        _plant(kind, workspace, host, f"outputs/{name}")

    export_build["export"] = export
    with pytest.raises(UnsafeWorkspaceFile):
        await export_build["run"]()
    assert export_build["uploads"] == []


async def test_the_build_never_writes_into_the_workspace(
    dirs: tuple[Path, Path, Path], export_build: dict[str, Any]
) -> None:
    """A link left where the bundle or archive used to be written would have the
    worker overwrite a file of its own."""
    _, host, _ = dirs

    def export(workspace: Path) -> None:
        (workspace / "outputs" / "model.ts").write_bytes(b"ts")
        for name in ("self-host.zip", "model.mar"):
            _plant("hardlink", workspace, host, f"outputs/{name}")

    export_build["export"] = export
    await export_build["run"]()
    assert len(export_build["uploads"]) == 3  # model.ts, bundle, archive
    assert (host / "secret").read_text(encoding="utf-8") == SECRET


def test_swapping_a_link_in_mid_read_never_leaks(dirs: tuple[Path, Path, Path]) -> None:
    """The check is on the opened file, so there is no gap to swap into."""
    workspace, host, _ = dirs
    target = workspace / "metrics.jsonl"
    _symlink(workspace / "probe", host / "secret")
    stop = threading.Event()

    def plain(path: Path) -> None:
        with path.open("x") as out:  # "x" never writes through a link
            out.write("plain")

    def swap() -> None:
        while not stop.is_set():
            for make in (plain, lambda p: p.symlink_to(host / "secret")):
                try:
                    target.unlink(missing_ok=True)
                    make(target)
                except OSError:  # Windows: the reader still holds it open
                    pass
                time.sleep(0.001)

    swapper = threading.Thread(target=swap)
    swapper.start()
    outcomes: set[object] = set()
    try:
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            try:
                outcomes.add(read_output(workspace, "metrics.jsonl"))
            except UnsafeWorkspaceFile:
                outcomes.add("rejected")
    finally:
        stop.set()
        swapper.join()
    assert SECRET.encode() not in outcomes
    assert {b"plain", "rejected"} <= outcomes  # the swap really did race the reads


def test_removing_the_workspace_does_not_follow_links(tmp_path: Path) -> None:
    host = tmp_path / "host"
    host.mkdir()
    (host / "secret").write_text(SECRET, encoding="utf-8")
    with tempfile.TemporaryDirectory(dir=tmp_path) as tmp:
        _dir_link(Path(tmp) / "outputs", host)
    assert not Path(tmp).exists()
    assert (host / "secret").read_text(encoding="utf-8") == SECRET


@pytest.mark.skipif(
    getattr(os, "getuid", lambda: -1)() != 0, reason="needs a root worker on POSIX"
)
def test_a_root_workers_chown_does_not_follow_links(
    dirs: tuple[Path, Path, Path],
) -> None:
    workspace, host, _ = dirs
    _symlink(workspace / "file-link", host / "secret")
    _symlink(workspace / "dir-link", host)
    assert sandbox_runner._container_user(workspace) == "10001:10001"
    assert os.stat(workspace / "outputs").st_uid == 10001
    assert os.stat(host).st_uid == 0
    assert os.stat(host / "secret").st_uid == 0
