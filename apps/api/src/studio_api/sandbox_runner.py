"""The isolation seam for every subprocess that runs user or AI-generated
code: agent snippets (`agent/sandbox.py`), training (`training/executor.py`),
explainability (`explain/worker.py`), prediction (`explain/predict.py`),
deployment export (`deploy/build.py`) and the codegen lint/test gate
(`mlmodels/codegen.py`). `resolve_launch` decides *how* a command launches;
`run` (blocking) and `stop` (asyncio) launch it and clean it up.

Whatever the code leaves in its workspace is untrusted too: a link there would
have the worker read, and upload, any file it can see. So once code has run,
read its files only through `read_output` / `copy_output` (both modes).

"subprocess" (the default) is a plain child process — no network isolation,
no CPU/RAM/disk caps. "container" mode runs the same command through
`docker run` in `settings.sandbox_image` with the controls of
docs/08-security.md §3: no network, non-root user, no capabilities,
no-new-privileges, CPU/RAM/PID caps, read-only rootfs with a size-capped
tmpfs /tmp. Killing the `docker` client does not stop its container, so each
one is named and removed explicitly on timeout, cancellation or error.

Exercised against a real Docker daemon (Docker Desktop) by
tests/test_sandbox_container.py, and by running the training, explanation,
prediction, export and codegen tests in this mode with `studio-api:dev`. Not
exercised: gVisor, GPUs (no flags are passed) and a Linux host's bind-mount
ownership.

Limitation: container mode needs the API (prediction runs there) and the
workers to run directly on the Docker host. A process that itself runs in a
container has no `docker` CLI or socket, and its temp directory does not exist
on the host. Mounting the Docker socket into it would hand it root on the host,
so that is not supported.
"""

import asyncio
import contextlib
import logging
import os
import shutil
import stat
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from studio_api.sandbox_env import child_env
from studio_api.settings import get_settings

logger = logging.getLogger("studio.sandbox")

# The non-root user apps/api/Dockerfile creates.
IMAGE_UID = 10001
# Everything outside /workspace and /tmp is read-only, so point every cache
# that torch, matplotlib and numba would put under $HOME at /tmp. USER is set
# because getpass.getuser() fails for a uid with no passwd entry.
_CONTAINER_ENV = {
    "HOME": "/tmp",
    "USER": "sandbox",
    "XDG_CACHE_HOME": "/tmp/.cache",
    "MPLCONFIGDIR": "/tmp/matplotlib",
    "NUMBA_CACHE_DIR": "/tmp/numba",
    "TORCH_HOME": "/tmp/torch",
}
_REMOVE_ATTEMPTS = 3
_STOP_GRACE_SECONDS = 10
# Cap for the workspace files that are parsed in memory (results, metrics).
MAX_PARSED_BYTES = 32 * 1024 * 1024
_COPY_CHUNK = 1024 * 1024


class SandboxUnavailable(RuntimeError):
    """Container mode is configured but docker cannot run the sandbox."""


class UnsafeWorkspaceFile(RuntimeError):
    """Sandboxed code left something in its workspace that must not be read."""


@dataclass
class Launch:
    """What to actually exec, and where. `cwd=None` means the launch
    command itself establishes the working directory (a container's `-v`
    mount + `-w`), so the caller must not also pass its own `cwd`."""

    argv: list[str]
    cwd: str | None
    extra_env: dict[str, str] = field(default_factory=dict)
    container_name: str | None = None

    def env(self) -> dict[str, str]:
        """The environment for the process spawned from `argv`. In container
        mode that is the docker client, not the sandboxed code (which gets its
        variables from `-e` flags)."""
        return child_env(self.extra_env) if self.container_name is None else _docker_env()


def _docker_env() -> dict[str, str]:
    # DOCKER_HOST/CONTEXT/CONFIG select the daemon; only the client sees them.
    return child_env({k: v for k, v in os.environ.items() if k.startswith("DOCKER_")})


def _container_user(workspace: Path) -> str:
    """The uid:gid to run as. The workspace is a 0700 temp directory owned by
    the worker, so a non-root worker lends the container its own uid. A root
    worker must not: it hands the workspace to the image's user instead.
    Windows has no uids and Docker Desktop's mounts are open to any of them."""
    getuid = getattr(os, "getuid", None)
    if getuid is not None:
        if getuid() != 0:
            return f"{getuid()}:{getattr(os, 'getgid')()}"  # noqa: B009 — absent on Windows
        chown = getattr(os, "chown")  # noqa: B009
        for path in (workspace, *workspace.rglob("*")):
            chown(path, IMAGE_UID, IMAGE_UID, follow_symlinks=False)
    return f"{IMAGE_UID}:{IMAGE_UID}"


def resolve_launch(
    workspace: Path, argv: list[str], extra_env: dict[str, str] | None = None
) -> Launch:
    """`argv` is specified as it would run directly on the host, e.g.
    `[sys.executable, "train.py"]` or `[sys.executable, "-m", "some.module"]`
    with `workspace` as the intended working directory. In "container" mode,
    the host interpreter path is meaningless inside the image, so it is
    swapped for the image's own `python` on the way in. Paths in `argv` must
    be relative to the workspace, and its files already written."""
    settings = get_settings()
    if settings.sandbox_mode != "container":
        return Launch(argv=list(argv), cwd=str(workspace), extra_env=dict(extra_env or {}))

    if shutil.which("docker") is None:
        raise SandboxUnavailable(
            "STUDIO_SANDBOX_MODE=container needs the `docker` executable on the worker's "
            "PATH, and there is none. Run the API and workers directly on a Docker host, "
            "or set STUDIO_SANDBOX_MODE=subprocess."
        )
    name = f"studio-sandbox-{uuid.uuid4().hex}"
    container_argv = ["python" if part == sys.executable else part for part in argv]
    runtime_flags = (
        ["--runtime", settings.sandbox_container_runtime]
        if settings.sandbox_container_runtime
        else []
    )
    env_flags = [
        flag
        for key, value in {**_CONTAINER_ENV, **(extra_env or {})}.items()
        for flag in ("-e", f"{key}={value}")
    ]
    return Launch(
        argv=[
            "docker", "run", "--rm",
            "--name", name,
            # A missing image must fail here, not be fetched from a public registry.
            "--pull", "never",
            *runtime_flags,
            "--network", "none",
            "--memory", settings.sandbox_memory_limit,
            # Equal to --memory: otherwise swap doubles the cap.
            "--memory-swap", settings.sandbox_memory_limit,
            "--cpus", settings.sandbox_cpu_limit,
            "--pids-limit", str(settings.sandbox_pids_limit),
            "--user", _container_user(workspace),
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--read-only",
            "--tmpfs", f"/tmp:rw,nosuid,nodev,mode=1777,size={settings.sandbox_tmp_size}",
            "-v", f"{workspace}:/workspace:rw",
            "-w", "/workspace",
            *env_flags,
            settings.sandbox_image,
            *container_argv,
        ],
        cwd=None,
        container_name=name,
    )


def remove_container(name: str | None) -> None:
    """Kill and delete a sandbox container. Call after the docker client is
    dead, so it cannot start the container afterwards. Retries because the
    daemon may still be creating it. Never raises: it runs on error paths."""
    if name is None:
        return
    for attempt in range(_REMOVE_ATTEMPTS):
        if attempt:
            time.sleep(0.5)
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            removed = subprocess.run(
                ["docker", "rm", "-f", name],
                capture_output=True, env=_docker_env(), timeout=30,
            )
            # `rm -f` exits 0 for a missing container too; it echoes the name
            # only when it actually removed one.
            if name.encode() in removed.stdout:
                return
    logger.warning("sandbox container %s was not found to remove", name)


def run(
    launch: Launch, *, timeout: float, encoding: str | None = None
) -> subprocess.CompletedProcess[str]:
    """`subprocess.run` with captured text output, which also removes the
    container if the wait ends any other way than the command exiting.
    `subprocess.TimeoutExpired` propagates to the caller, and a container that
    never started (no image, no daemon) raises `SandboxUnavailable`."""
    if launch.container_name is not None:
        encoding = "utf-8"  # the container's, whatever the host locale is
    try:
        proc = subprocess.run(
            launch.argv, cwd=launch.cwd, env=launch.env(), capture_output=True, text=True,
            encoding=encoding, errors="replace" if encoding else None, timeout=timeout,
        )
    except BaseException:
        remove_container(launch.container_name)
        raise
    # 125 with a "docker:" message is docker itself failing, not the code.
    if launch.container_name and proc.returncode == 125 and proc.stderr.startswith("docker:"):
        raise SandboxUnavailable(proc.stderr.strip())
    return proc


async def stop(process: asyncio.subprocess.Process, launch: Launch) -> None:
    """Stop a still-running process started from `launch`."""
    if launch.container_name is None:
        # ProcessLookupError: it exited on its own before the signal.
        with contextlib.suppress(ProcessLookupError):
            process.terminate()
        try:
            await asyncio.wait_for(process.wait(), timeout=_STOP_GRACE_SECONDS)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
        return
    # No graceful phase: Python as a container's PID 1 ignores SIGTERM.
    with contextlib.suppress(ProcessLookupError):
        process.kill()
    await process.wait()
    await asyncio.to_thread(remove_container, launch.container_name)


if sys.platform == "win32":
    import ctypes
    import msvcrt

    def _final_path(fd: int) -> str:
        """Where the open handle really is, after every link and junction."""
        buffer = ctypes.create_unicode_buffer(32768)
        handle = ctypes.c_void_p(msvcrt.get_osfhandle(fd))
        if not ctypes.windll.kernel32.GetFinalPathNameByHandleW(handle, buffer, len(buffer), 0):
            raise ctypes.WinError()
        return buffer.value.removeprefix("\\\\?\\")

    def _open_beneath(workspace: Path, parts: tuple[str, ...]) -> int:
        """There is no O_NOFOLLOW here, so check the opened handle instead: it
        must be exactly where the name says, whatever was swapped in meanwhile."""
        path = workspace
        for part in ("", *parts):
            path = path / part
            if os.lstat(path).st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise OSError("is a link or junction")
        fd = os.open(path, os.O_RDONLY | os.O_BINARY)
        expected = os.path.join(os.path.realpath(workspace.parent), workspace.name, *parts)
        if os.path.normcase(_final_path(fd)) != os.path.normcase(expected):
            os.close(fd)
            raise OSError("leads outside the workspace")
        return fd

else:

    def _open_beneath(workspace: Path, parts: tuple[str, ...]) -> int:
        """Open one component at a time, following no link at any of them.
        O_NONBLOCK so that opening a FIFO cannot hang the worker."""
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        fd = os.open(workspace, flags | os.O_DIRECTORY)
        for index, part in enumerate(parts):
            directory = os.O_DIRECTORY if index < len(parts) - 1 else 0
            try:
                child = os.open(part, flags | directory, dir_fd=fd)
            finally:
                os.close(fd)
            fd = child
        return fd


def _rejected(relative: str, reason: str) -> UnsafeWorkspaceFile:
    return UnsafeWorkspaceFile(
        f"refusing to read {relative!r} from the sandbox workspace: {reason}"
    )


@contextlib.contextmanager
def _open_output(workspace: Path, relative: str, max_bytes: int) -> Iterator[BinaryIO | None]:
    """A handle on a regular, singly-linked file inside the workspace, or None
    if there is no such file. Anything else there raises."""
    try:
        fd = _open_beneath(workspace, PurePosixPath(relative).parts)
    except FileNotFoundError:
        yield None
        return
    except OSError as exc:
        raise _rejected(relative, f"it is not a plain file ({exc.strerror or exc})") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise _rejected(relative, "it is not a regular file")
        if info.st_nlink > 1:
            raise _rejected(relative, "it is hard-linked")
        if info.st_size > max_bytes:
            raise _rejected(relative, f"it is larger than {max_bytes} bytes")
        with open(fd, "rb", closefd=False) as handle:
            yield handle
    finally:
        os.close(fd)


def read_output(
    workspace: Path, relative: str, *, max_bytes: int = MAX_PARSED_BYTES
) -> bytes | None:
    """The contents of a file sandboxed code wrote, or None if it wrote none."""
    with _open_output(workspace, relative, max_bytes) as source:
        if source is None:
            return None
        data = source.read(max_bytes + 1)  # it may still be growing
    if len(data) > max_bytes:
        raise _rejected(relative, f"it is larger than {max_bytes} bytes")
    return data


def copy_output(workspace: Path, relative: str, dest_dir: Path) -> Path | None:
    """Copy a file sandboxed code wrote into `dest_dir`, which must be a
    directory no sandbox can write to, and return the copy (None if there is no
    such file). Upload or re-read the copy, never the workspace path."""
    max_bytes = get_settings().sandbox_max_output_bytes
    with _open_output(workspace, relative, max_bytes) as source:
        if source is None:
            return None
        dest = dest_dir / PurePosixPath(relative).name
        copied = 0
        with dest.open("xb") as out:
            while chunk := source.read(_COPY_CHUNK):
                copied += len(chunk)
                if copied > max_bytes:
                    raise _rejected(relative, f"it is larger than {max_bytes} bytes")
                out.write(chunk)
    return dest
