"""The isolation seam for every subprocess that runs user or AI-generated
code: agent snippets (`agent/sandbox.py`), training (`training/executor.py`),
explainability (`explain/worker.py`), prediction (`explain/predict.py`),
deployment export (`deploy/build.py`) and the codegen lint/test gate
(`mlmodels/codegen.py`). `resolve_launch` decides *how* a command launches;
`run` (blocking) and `stop` (asyncio) launch it and clean it up.

Whatever the code leaves in its workspace is untrusted too: a link there would
have the worker read, and upload, any file it can see. So once code has run,
read its files only through `read_output` / `copy_output` (both modes).

`settings.sandbox_mode` picks one of three:

"subprocess" (the default) is a plain child process: no network isolation,
no CPU/RAM/disk caps. "container" runs the same command through `docker run`
in `settings.sandbox_image` with the controls of docs/08-security.md §3: no
network, non-root user, no capabilities, no-new-privileges, CPU/RAM/PID caps,
read-only rootfs with a size-capped tmpfs /tmp. It needs the API (prediction
runs there) and the workers to run directly on the Docker host. Killing the
`docker` client does not stop its container, so each one is named and removed
explicitly on timeout, cancellation or error.

"broker" is for an API and workers that are containers themselves: they cannot
be given the Docker socket (that is root on the host), so `sandbox_broker` holds
it and runs the same `docker run`. The launch is `sandbox_client.py`, which
passes its pipes to the broker. Workspaces must be direct children of
`settings.sandbox_workspace_root`, which has to be the volume the broker mounts
into sandboxes. Image and limits are the broker's own settings, not this
process's.

Make every directory that goes to `resolve_launch` with `workspace()`: it is
locked while in use, so that `clean_workspaces` can tell what a killed process
left behind.

tests/test_sandbox_container.py runs container mode against a real daemon;
tests/test_sandbox_broker.py runs broker mode against a fake one. Not
exercised: gVisor, GPUs (no flags are passed) and a Linux host's bind-mount
ownership.
"""

import asyncio
import contextlib
import io
import json
import logging
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import IO, BinaryIO

from studio_api import sandbox_client
from studio_api.sandbox_broker import IMAGE_UID, docker_run_argv
from studio_api.sandbox_env import child_env
from studio_api.settings import get_settings

logger = logging.getLogger("studio.sandbox")

_REMOVE_ATTEMPTS = 3
_STOP_GRACE_SECONDS = 10
# Cap for the workspace files that are parsed in memory (results, metrics).
MAX_PARSED_BYTES = 32 * 1024 * 1024
# What `run` keeps of each output stream; the rest is read and dropped.
MAX_OUTPUT_BYTES = 1024 * 1024
_WAIT_STEP_SECONDS = 0.05
_DRAIN_SECONDS = 5
# Starts the line `run` puts on output it has cut.
OUTPUT_CUT = "[output cut:"
_COPY_CHUNK = 1024 * 1024
# Covers the moment between creating a workspace and locking it, no more: a
# crashed worker restarts at once.
_ABANDONED_AFTER_SECONDS = 5
_MAX_MESSAGE_CHARS = 2000


class SandboxUnavailable(RuntimeError):
    """Container or broker mode is configured but cannot run the sandbox."""


class UnsafeWorkspaceFile(RuntimeError):
    """Sandboxed code left something in its workspace that must not be read."""


class OutputTooLarge(RuntimeError):
    """The command printed more than a caller that needs all of it can take."""


class Cancelled(RuntimeError):
    """`run` was told to stop; the command was killed."""


@dataclass
class Launch:
    """What to actually exec, and where. `cwd=None` means the launch
    command itself establishes the working directory (a container's `-v`
    mount + `-w`), so the caller must not also pass its own `cwd`."""

    argv: list[str]
    cwd: str | None
    extra_env: dict[str, str] = field(default_factory=dict)
    container_name: str | None = None
    broker_socket: str | None = None  # set in broker mode only
    memory_capped: bool = False  # the caller's memory_mb is the container's limit

    def env(self) -> dict[str, str]:
        """The environment for the process spawned from `argv`. In container
        mode that is the docker client, not the sandboxed code (which gets its
        variables from `-e` flags); in broker mode it is `sandbox_client`, whose
        request is in `extra_env`."""
        if self.container_name is None or self.broker_socket is not None:
            return child_env(self.extra_env)
        return _docker_env()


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
    workspace: Path,
    argv: list[str],
    extra_env: dict[str, str] | None = None,
    *,
    serving: bool = False,
    memory_mb: int | None = None,
) -> Launch:
    """`argv` is specified as it would run directly on the host, e.g.
    `[sys.executable, "train.py"]` or `[sys.executable, "-m", "some.module"]`
    with `workspace` as the intended working directory. In "container" and
    "broker" mode, the host interpreter path is meaningless inside the image, so it is
    swapped for the image's own `python` on the way in. Paths in `argv` must
    be relative to the workspace, and its files already written.

    `serving` is for a model server: the caller's stdin reaches the code, and the
    container gets the serving memory limit.

    `memory_mb` lowers the container's memory limit (container mode only: the
    broker's callers choose no Docker options)."""
    settings = get_settings()
    if settings.sandbox_mode == "subprocess":
        return Launch(argv=list(argv), cwd=str(workspace), extra_env=dict(extra_env or {}))

    name = f"studio-sandbox-{uuid.uuid4().hex}"
    container_argv = ["python" if part == sys.executable else part for part in argv]
    if settings.sandbox_mode == "broker":
        return _broker_launch(
            workspace, name, container_argv, extra_env or {},
            settings.sandbox_broker_socket, settings.sandbox_workspace_root, serving,
        )
    if shutil.which("docker") is None:
        raise SandboxUnavailable(
            "STUDIO_SANDBOX_MODE=container needs the `docker` executable on the worker's "
            "PATH, and there is none. Run the API and workers directly on a Docker host, "
            "or use STUDIO_SANDBOX_MODE=broker."
        )
    memory = settings.sandbox_serve_memory_limit if serving else settings.sandbox_memory_limit
    capped = memory_mb is not None and memory_mb * 1024**2 < _docker_bytes(memory)
    return Launch(
        argv=docker_run_argv(
            name=name,
            image=settings.sandbox_image,
            memory=f"{memory_mb}m" if capped else memory,
            cpus=settings.sandbox_cpu_limit,
            pids=settings.sandbox_pids_limit,
            tmp_size=settings.sandbox_tmp_size,
            runtime=settings.sandbox_container_runtime,
            user=_container_user(workspace),
            mount=[*(["-i"] if serving else []), "-v", f"{workspace}:/workspace:rw"],
            env=extra_env or {},
            argv=container_argv,
        ),
        cwd=None,
        container_name=name,
        memory_capped=capped,
    )


def _docker_bytes(size: str) -> float:
    """Docker's "512m", "2g" or plain bytes; unbounded if it is something else."""
    found = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([bkmg]?)b?", size.strip().lower())
    if not found:
        return float("inf")
    return float(float(found[1]) * 1024 ** "bkmg".index(found[2] or "b"))


def _broker_launch(
    workspace: Path,
    name: str,
    argv: list[str],
    env: dict[str, str],
    socket_path: str,
    root: str,
    serving: bool,
) -> Launch:
    # The broker is told a directory name only, and looks for it in its volume.
    inside = Path(root or tempfile.gettempdir()).resolve()
    if workspace.parent.resolve() != inside or not re.fullmatch(
        r"[A-Za-z0-9_.-]+", workspace.name
    ):
        raise SandboxUnavailable(
            f"broker mode needs the workspace to be a directory directly inside {inside} "
            f"(STUDIO_SANDBOX_WORKSPACE_ROOT, the shared volume), not {workspace}"
        )
    if not os.path.exists(socket_path):
        raise SandboxUnavailable(
            f"there is no sandbox broker socket at {socket_path}: is the broker running?"
        )
    request = {
        "socket": socket_path,
        "op": "run",
        "name": name,
        "workspace": workspace.name,
        "argv": argv,
        "env": env,
        "stdin": serving,
        "serve": serving,
    }
    return Launch(
        argv=[sys.executable, "-I", sandbox_client.__file__],
        cwd=None,
        extra_env={sandbox_client.REQUEST_VAR: json.dumps(request)},
        container_name=name,
        broker_socket=socket_path,
    )


def launch_failure(launch: Launch, returncode: int, stderr: str) -> str | None:
    """Why the sandbox never ran the code, or could not finish it, if that is
    what this exit means. `stderr` may be just its tail. Code that fakes this
    costs its own owner that run and nothing else."""
    if launch.container_name is None or returncode not in (125, 126, 127):
        return None
    lines = stderr.strip().splitlines()
    # The broker's line is the last one: the code may have written before it.
    if (
        launch.broker_socket
        and returncode == 125
        and lines
        and lines[-1].startswith(sandbox_client.ERROR_PREFIX)
    ):
        return lines[-1][:_MAX_MESSAGE_CHARS]
    # docker itself failing: it says "docker: ..." and then how to get help.
    for index, line in enumerate(lines):
        if line.startswith("docker:"):
            return "\n".join(
                part for part in lines[index:]
                if part and not part.startswith(("Run 'docker", "See 'docker"))
            )[:_MAX_MESSAGE_CHARS]
    return None


def remove_container(launch: Launch) -> None:
    """Kill and delete the launch's sandbox container, if it has one. Call after
    the client process has been killed, so it cannot start the container
    afterwards. Never raises: it runs on error paths."""
    name = launch.container_name
    if name is None:
        return
    if launch.broker_socket is not None:
        try:
            sandbox_client.remove(launch.broker_socket, name)
        except Exception as exc:
            logger.warning("sandbox container %s was not removed: %s", name, exc)
        return
    # Retries because the daemon may still be creating it.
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


class _Tail:
    """Drains a pipe on its own thread, keeping only the last `limit` bytes."""

    def __init__(self, pipe: IO[bytes] | None, limit: int) -> None:
        assert pipe is not None
        self.limit = limit
        self.cut = False
        self._data = bytearray()
        self.thread = threading.Thread(target=self._drain, args=(pipe,), daemon=True)
        self.thread.start()

    def _drain(self, pipe: IO[bytes]) -> None:
        # Closed here and nowhere else: closing under a blocked read can deadlock.
        with pipe:
            while chunk := os.read(pipe.fileno(), _COPY_CHUNK):
                self._data += chunk
                if len(self._data) > self.limit:
                    self.cut = True
                    del self._data[: -self.limit]

    def text(self, encoding: str | None) -> str:
        """Decoded as `subprocess.run(text=True)` would, except that bytes that
        do not decode (such as a character cut in half) are replaced."""
        raw = io.BytesIO(bytes(self._data))
        text = io.TextIOWrapper(raw, encoding=encoding, errors="replace").read()
        if self.cut:
            return f"{OUTPUT_CUT} only the last {self.limit} bytes are kept]\n{text}"
        return text


def _wait(
    proc: subprocess.Popen[bytes],
    tails: tuple[_Tail, ...],
    timeout: float,
    cancel: threading.Event | None,
) -> None:
    """Until the process has exited and its pipes are closed, which something
    it started may delay."""
    deadline = time.monotonic() + timeout
    while True:
        reading = [tail.thread for tail in tails if tail.thread.is_alive()]
        if not reading and proc.poll() is not None:
            return
        if cancel is not None and cancel.is_set():
            raise Cancelled("the sandboxed command was cancelled")
        if time.monotonic() > deadline:
            raise subprocess.TimeoutExpired(proc.args, timeout)
        if reading:
            reading[0].join(_WAIT_STEP_SECONDS)
        else:
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(_WAIT_STEP_SECONDS)


def run(
    launch: Launch,
    *,
    timeout: float,
    encoding: str | None = None,
    whole_stdout: bool = False,
    cancel: threading.Event | None = None,
) -> subprocess.CompletedProcess[str]:
    """`subprocess.run` with captured text output, which also removes the
    container if the wait ends any other way than the command exiting.
    `subprocess.TimeoutExpired` propagates to the caller, and a container that
    never started (no image, no daemon) or a broker that failed raises
    `SandboxUnavailable`. Setting `cancel` stops the command and raises
    `Cancelled`.

    Only the last `MAX_OUTPUT_BYTES` of each stream are kept, after a line
    saying so. A caller that parses stdout passes `whole_stdout`: it gets up to
    `MAX_PARSED_BYTES` of it, and `OutputTooLarge` rather than a part."""
    if launch.container_name is not None:
        encoding = "utf-8"  # the container's, whatever the host locale is
    proc: subprocess.Popen[bytes] | None = None
    tails: list[_Tail] = []
    try:
        proc = subprocess.Popen(
            launch.argv, cwd=launch.cwd, env=launch.env(),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        stdout = _Tail(proc.stdout, MAX_PARSED_BYTES if whole_stdout else MAX_OUTPUT_BYTES)
        tails.append(stdout)
        stderr = _Tail(proc.stderr, MAX_OUTPUT_BYTES)
        tails.append(stderr)
        _wait(proc, (stdout, stderr), timeout, cancel)
    except BaseException as exc:
        if proc is not None:
            proc.kill()
            proc.wait()
        # Before draining: in broker mode the container holds the pipes.
        remove_container(launch)
        for tail in tails:
            tail.thread.join(_DRAIN_SECONDS)
        if isinstance(exc, subprocess.TimeoutExpired):
            raise subprocess.TimeoutExpired(
                launch.argv, timeout, stdout.text(encoding), stderr.text(encoding)
            ) from None
        raise
    done = subprocess.CompletedProcess(
        launch.argv, proc.returncode, stdout.text(encoding), stderr.text(encoding)
    )
    if failure := launch_failure(launch, done.returncode, done.stderr):
        raise SandboxUnavailable(failure)
    if whole_stdout and stdout.cut and done.returncode == 0:
        raise OutputTooLarge(f"output too large: more than {stdout.limit} bytes on stdout")
    return done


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
    # Remove first: `wait` also waits for the pipes, and nobody may be reading them.
    await asyncio.to_thread(remove_container, launch)
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(process.wait(), timeout=_STOP_GRACE_SECONDS)


@contextlib.contextmanager
def workspace() -> Iterator[Path]:
    """A new directory to hand to `resolve_launch`, removed afterwards."""
    root = get_settings().sandbox_workspace_root or None
    directory = tempfile.TemporaryDirectory(dir=root)
    with _in_use(directory.name), directory as path:
        yield Path(path)


def clean_workspaces() -> None:
    """Remove what killed processes left in the workspace root. A live owner
    holds a lock on its directory, so any number of processes may share the
    root. Only for a configured root: everything old and unlocked in it goes."""
    root = get_settings().sandbox_workspace_root
    if not root:
        return
    try:
        with os.scandir(root) as entries:
            paths = [entry.path for entry in entries]
    except OSError as exc:
        logger.warning("could not clean the workspace root %s: %s", root, exc)
        return
    for path in paths:
        try:
            _remove_if_abandoned(path)
        except Exception as exc:  # e.g. RecursionError on a very deep tree
            logger.warning("could not remove the abandoned workspace %s: %r", path, exc)


if sys.platform == "win32":
    import ctypes
    import msvcrt

    @contextlib.contextmanager
    def _in_use(path: str) -> Iterator[None]:
        yield

    def _remove_if_abandoned(path: str) -> None:
        return  # without locks there is no telling what is in use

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
    import fcntl

    @contextlib.contextmanager
    def _in_use(path: str) -> Iterator[None]:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH)
            yield
        finally:
            os.close(fd)

    def _remove_if_abandoned(path: str) -> None:
        info = os.lstat(path)
        if time.time() - info.st_mtime < _ABANDONED_AFTER_SECONDS:
            return
        directory = stat.S_ISDIR(info.st_mode)
        if not directory and not stat.S_ISREG(info.st_mode):
            os.unlink(path)  # a link goes, never what it points at
            return
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return  # in use
            if not directory:
                os.unlink(path)
                return
            # Sandboxed code may have left directories nothing can be removed from.
            os.chmod(path, 0o700)
            for parent, names, _ in os.walk(path):
                for child in (os.path.join(parent, name) for name in names):
                    if not os.path.islink(child):
                        os.chmod(child, 0o700)
            shutil.rmtree(path)
            logger.info("removed the abandoned workspace %s", path)
        finally:
            os.close(fd)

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
