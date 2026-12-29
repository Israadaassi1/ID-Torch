"""The only process that holds the Docker socket, for `STUDIO_SANDBOX_MODE=broker`.

Run as `python -m studio_api.sandbox_broker`. Whoever can open its unix socket
can ask it to run `python ...` on one directory of the workspaces volume, or to
remove such a run; never to choose a docker flag, image, user, mount or limit.
("serve" picks the broker's own model-server memory limit over its usual one.)
It is root on the host in effect, so: standard library only, no application
settings, no secrets.

Protocol (SOCK_SEQPACKET, so one message is one whole request):
  {"op": "run", "name", "workspace", "argv", "env", "stdin", "serve"} + stdin, stdout and
  stderr descriptors -> {"exit": code} once the sandbox has ended.
  {"op": "remove", "name"} -> {"ok": true} once the container is gone.
Failures answer {"error": message}. A client that disconnects ends its run.
Above `max_concurrent`, a run waits its turn for as long as its client does.
"""

import contextlib
import json
import logging
import os
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field

logger = logging.getLogger("studio.sandbox.broker")

# The non-root user apps/api/Dockerfile creates, which the api and worker run as.
IMAGE_UID = 10001
DEFAULT_SOCKET = "/run/studio-sandbox/broker.sock"
LABEL = "studio.sandbox.volume"
MAX_REQUEST_BYTES = 64 * 1024
_REQUEST_TIMEOUT_SECONDS = 5
_DOCKER_SECONDS = 10  # one docker command
# Ending one run, and everything after SIGTERM: inside the compose stop_grace_period.
_DESTROY_SECONDS = 20
_SHUTDOWN_SECONDS = 35
_MAX_WAITING = 128
# Connections beyond those of runs, so that `remove` always gets one.
_SPARE_CONNECTIONS = 64
_REMEMBERED_REMOVALS = 10_000

# Everything outside /workspace and /tmp is read-only, so point every cache
# that torch, matplotlib and numba would put under $HOME at /tmp. USER is set
# because getpass.getuser() fails for a uid with no passwd entry.
CONTAINER_ENV = {
    "HOME": "/tmp",
    "USER": "sandbox",
    "XDG_CACHE_HOME": "/tmp/.cache",
    "MPLCONFIGDIR": "/tmp/matplotlib",
    "NUMBA_CACHE_DIR": "/tmp/numba",
    "TORCH_HOME": "/tmp/torch",
}

_NAME = re.compile(r"studio-sandbox-[0-9a-f]{32}")
_WORKSPACE = re.compile(r"(?!-)(?!\.{1,2}\Z)[A-Za-z0-9_.-]{1,255}")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_VOLUME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]+")


def docker_run_argv(
    *,
    name: str,
    image: str,
    memory: str,
    cpus: str,
    pids: int,
    tmp_size: str,
    runtime: str,
    user: str,
    mount: list[str],
    env: Mapping[str, str],
    argv: list[str],
) -> list[str]:
    """The `docker run` of a sandbox, shared with `sandbox_runner`'s container
    mode so the hardening cannot differ. `mount` provides /workspace."""
    return [
        "docker", "run", "--rm",
        "--name", name,
        # A missing image must fail here, not be fetched from a public registry.
        "--pull", "never",
        *(["--runtime", runtime] if runtime else []),
        "--network", "none",
        "--memory", memory,
        # Equal to --memory: otherwise swap doubles the cap.
        "--memory-swap", memory,
        "--cpus", cpus,
        "--pids-limit", str(pids),
        "--user", user,
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--read-only",
        "--tmpfs", f"/tmp:rw,nosuid,nodev,mode=1777,size={tmp_size}",
        *mount,
        "-w", "/workspace",
        *(flag for key, value in {**CONTAINER_ENV, **env}.items()
          for flag in ("-e", f"{key}={value}")),
        image,
        *argv,
    ]


@dataclass(frozen=True)
class Config:
    socket_path: str
    volume: str
    image: str
    memory: str
    cpus: str
    pids: int
    tmp_size: str
    runtime: str
    max_concurrent: int
    serve_memory: str

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "Config":
        def get(name: str, default: str = "") -> str:
            return env.get(f"STUDIO_SANDBOX_{name}") or default

        volume = get("WORKSPACES_VOLUME")
        if not _VOLUME.fullmatch(volume):
            raise SystemExit("STUDIO_SANDBOX_WORKSPACES_VOLUME must name a docker volume")
        return cls(
            socket_path=get("BROKER_SOCKET", DEFAULT_SOCKET),
            volume=volume,
            image=get("IMAGE", "studio-api:dev"),
            memory=get("MEMORY_LIMIT", "2g"),
            cpus=get("CPU_LIMIT", "2"),
            pids=int(get("PIDS_LIMIT", "512")),
            tmp_size=get("TMP_SIZE", "512m"),
            runtime=get("CONTAINER_RUNTIME"),
            max_concurrent=int(get("MAX_CONCURRENT", "16")),
            serve_memory=get("SERVE_MEMORY_LIMIT", "1g"),
        )


class Refused(Exception):
    """Answered to the client as {"error": ...}."""


def _text(value: object) -> bool:
    if not isinstance(value, str) or "\0" in value:
        return False
    try:
        value.encode()  # a lone surrogate from a \ud800 escape
    except UnicodeEncodeError:
        return False
    return True


def parse_request(data: bytes) -> dict[str, object]:
    if len(data) > MAX_REQUEST_BYTES:
        raise Refused("the request is too large")
    try:
        request = json.loads(data)
    except (ValueError, RecursionError) as exc:
        raise Refused("the request is not JSON") from exc
    if not isinstance(request, dict):
        raise Refused("the request is not an object")
    keys = {
        "run": {"op", "name", "workspace", "argv", "env", "stdin", "serve"},
        "remove": {"op", "name"},
    }
    op = request.get("op")
    if not isinstance(op, str) or op not in keys:
        raise Refused("unknown op")
    if set(request) - keys[op]:
        raise Refused("unknown keys")
    name = request.get("name")
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise Refused("bad name")
    if op == "remove":
        return request
    workspace = request.get("workspace")
    if not isinstance(workspace, str) or not _WORKSPACE.fullmatch(workspace):
        raise Refused("bad workspace")
    argv = request.get("argv")
    if not isinstance(argv, list) or not argv or not all(map(_text, argv)) or argv[0] != "python":
        raise Refused("argv must be a list of strings that starts with 'python'")
    env = request.setdefault("env", {})
    if not isinstance(env, dict) or not all(
        _ENV_NAME.fullmatch(key) and _text(value) for key, value in env.items()
    ):
        raise Refused("bad env")
    for flag in ("stdin", "serve"):
        if not isinstance(request.setdefault(flag, False), bool):
            raise Refused(f"bad {flag}")
    return request


def _docker(*args: str, deadline: float | None = None) -> subprocess.CompletedProcess[str]:
    timeout: float = _DOCKER_SECONDS
    if deadline is not None:
        timeout = max(0.1, min(timeout, deadline - time.monotonic()))
    return subprocess.run(
        ["docker", *args], capture_output=True, text=True, stdin=subprocess.DEVNULL,
        timeout=timeout,
    )


def _remove(name: str, deadline: float) -> None:
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        _docker("rm", "-f", name, deadline=deadline)


def _listed(name: str, deadline: float) -> bool | None:
    """Whether the container exists, in any state. None: docker would not say."""
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        listed = _docker("ps", "-a", "-q", "--filter", f"name=^/{name}$", deadline=deadline)
        if listed.returncode == 0:
            return bool(listed.stdout.strip())
    return None


def _gone(name: str, deadline: float) -> bool:
    """Remove the container, if it is there, until docker says it is not."""
    while _listed(name, deadline) is not False:
        if time.monotonic() >= deadline:
            logger.error("gave up removing sandbox container %s: it may still be there", name)
            return False
        _remove(name, deadline)
        time.sleep(0.25)
    return True


def _destroy(client: "subprocess.Popen[bytes]", name: str) -> None:
    """End a run that is still going. The client is left alive until the
    container exists: killed while the daemon is still creating it, the container
    would appear after `rm` had found nothing. It must die before `rm`, which
    the daemon stalls while an attached client is not reading its output."""
    deadline = time.monotonic() + _DESTROY_SECONDS
    created = deadline - _DESTROY_SECONDS / 2
    while client.poll() is None and time.monotonic() < created and not _listed(name, created):
        time.sleep(0.1)
    client.kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        client.wait(5)
    _gone(name, deadline)


def _hung_up(conn: socket.socket, wait: float) -> bool:
    # A client sends nothing after its request, so readable means it is gone.
    return bool(select.select([conn], [], [], wait)[0])


@dataclass
class Job:
    cancel: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)


class Broker:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.closing = threading.Event()
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        # Names already removed: a `run` for one that arrives late must not start.
        self._removed: OrderedDict[str, None] = OrderedDict()
        self._slots = threading.BoundedSemaphore(config.max_concurrent)
        self._max_runs = config.max_concurrent + _MAX_WAITING  # running or waiting
        self._connections = threading.BoundedSemaphore(self._max_runs + _SPARE_CONNECTIONS)

    def sweep(self, deadline: float | None = None) -> None:
        """Remove every sandbox of this broker's volume, and no one else's."""
        listed = _docker(
            "ps", "-a", "-q", "--filter", f"label={LABEL}={self.config.volume}", deadline=deadline
        )
        if listed.returncode != 0:
            raise RuntimeError(f"docker ps failed: {listed.stderr.strip()}")
        for container in listed.stdout.split():
            logger.warning("removing leftover sandbox container %s", container)
            _docker("rm", "-f", container, deadline=deadline)

    def _start(self, request: Mapping[str, object], fds: list[int]) -> "subprocess.Popen[bytes]":
        config = self.config
        name, workspace = str(request["name"]), str(request["workspace"])
        argv, env = request["argv"], request["env"]
        assert isinstance(argv, list) and isinstance(env, dict)
        mount = [
            *(["-i"] if request["stdin"] else []),
            "--label", f"{LABEL}={config.volume}",
            "--mount",
            f"type=volume,src={config.volume},dst=/workspace,volume-subpath={workspace}",
        ]
        command = docker_run_argv(
            name=name, image=config.image, cpus=config.cpus,
            memory=config.serve_memory if request["serve"] else config.memory,
            pids=config.pids, tmp_size=config.tmp_size, runtime=config.runtime,
            user=f"{IMAGE_UID}:{IMAGE_UID}", mount=mount, env=env, argv=argv,
        )
        return subprocess.Popen(
            command,
            stdin=fds[0] if request["stdin"] else subprocess.DEVNULL,
            stdout=fds[1],
            stderr=fds[2],
        )

    def _take_slot(self, conn: socket.socket, name: str, job: Job) -> bool:
        """Wait for a slot. False: the client hung up, the run was removed or
        the broker is stopping."""
        waited = False
        while not (job.cancel.is_set() or self.closing.is_set() or _hung_up(conn, 0)):
            if self._slots.acquire(timeout=0.1):
                return True
            if not waited:
                logger.info("%s waits: %d sandboxes are running", name, self.config.max_concurrent)
                waited = True
        return False

    def _supervise(
        self, conn: socket.socket, request: Mapping[str, object], fds: list[int], job: Job
    ) -> int:
        """Start the docker client and see it through. Its exit code."""
        name = str(request["name"])
        try:
            client = self._start(request, fds)
        finally:
            # Only the docker client may hold them, or readers never see EOF.
            while fds:
                os.close(fds.pop())
        while client.poll() is None:
            if _hung_up(conn, 0.05) or job.cancel.is_set() or self.closing.is_set():
                _destroy(client, name)
                return client.returncode if client.returncode is not None else -9
        code = client.returncode
        # Killed, or docker itself failed: --rm may not have happened.
        if code < 0 or 125 <= code <= 127:
            _gone(name, time.monotonic() + _DESTROY_SECONDS)
        return code

    def _run(
        self, conn: socket.socket, request: Mapping[str, object], fds: list[int]
    ) -> dict[str, object] | None:
        """The reply, or None if the client is no longer there."""
        name = str(request["name"])
        with self._lock:
            if self.closing.is_set():
                raise Refused("the broker is shutting down")
            if name in self._jobs or name in self._removed:
                raise Refused("this name was already used")
            if len(self._jobs) >= self._max_runs:
                raise Refused("too many sandboxes are already waiting")
            job = self._jobs[name] = Job()
        code = 137  # removed while it waited
        try:
            if self._take_slot(conn, name, job):
                try:
                    code = self._supervise(conn, request, fds, job)
                finally:
                    self._slots.release()
        finally:
            with self._lock:
                del self._jobs[name]
            job.done.set()
        if _hung_up(conn, 0):
            return None
        if self.closing.is_set():
            raise Refused("the broker is shutting down")
        return {"exit": 128 - code if code < 0 else code}

    def _cancel(self, name: str) -> dict[str, object]:
        with self._lock:
            self._removed[name] = None
            while len(self._removed) > _REMEMBERED_REMOVALS:
                self._removed.popitem(last=False)
            job = self._jobs.get(name)
        deadline = time.monotonic() + _DESTROY_SECONDS
        if job is not None:
            job.cancel.set()
            job.done.wait(_DESTROY_SECONDS)
        if not _gone(name, max(deadline, time.monotonic() + 5)):
            raise Refused("the container could not be removed")
        return {"ok": True}

    def handle(self, conn: socket.socket) -> None:
        if sys.platform == "win32":
            raise RuntimeError("the broker needs unix sockets")
        fds: list[int] = []
        try:
            conn.settimeout(_REQUEST_TIMEOUT_SECONDS)
            data, fds, flags, _ = socket.recv_fds(conn, MAX_REQUEST_BYTES + 1, 3)
            if not data:
                return  # the healthcheck: connect and hang up
            try:
                if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
                    raise Refused("the request is too large")
                request = parse_request(data)
                if len(fds) != (3 if request["op"] == "run" else 0):
                    raise Refused("wrong number of descriptors")
                reply = (
                    self._run(conn, request, fds)
                    if request["op"] == "run"
                    else self._cancel(str(request["name"]))
                )
            except Refused as exc:
                logger.warning("refused: %s", exc)
                reply = {"error": str(exc)}
            except Exception as exc:  # e.g. an argument list too long for exec
                logger.exception("request failed")
                reply = {"error": f"{type(exc).__name__}: {exc}"}
            if reply is not None:
                conn.sendall(json.dumps(reply).encode())
        except OSError as exc:  # a silent or vanished client
            logger.info("connection dropped: %s", exc)
        finally:
            for fd in fds:
                os.close(fd)
            conn.close()
            self._connections.release()

    def serve(self) -> None:
        if sys.platform == "win32":
            raise RuntimeError("the broker needs unix sockets")
        path = self.config.socket_path
        self.sweep()
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)
        threads: list[threading.Thread] = []
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as server:
            server.bind(path)
            # The volume holding it is mounted only into the api and worker.
            os.chmod(path, 0o666)
            server.listen(_SPARE_CONNECTIONS)
            server.settimeout(0.2)
            logger.info("listening on %s", path)
            while not self.closing.is_set():
                try:
                    conn, _ = server.accept()
                except TimeoutError:
                    continue
                if not self._connections.acquire(blocking=False):
                    conn.close()
                    continue
                threads = [t for t in threads if t.is_alive()]
                threads.append(threading.Thread(target=self.handle, args=(conn,), daemon=True))
                threads[-1].start()
        deadline = time.monotonic() + _SHUTDOWN_SECONDS
        for thread in threads:
            thread.join(max(0.0, deadline - time.monotonic()))
        try:
            self.sweep(deadline)
        except Exception:  # the next start sweeps again
            logger.exception("could not remove the leftover sandboxes")


def check(config: Config) -> None:
    """The healthcheck: the broker is listening and docker has the image."""
    if sys.platform == "win32":
        raise RuntimeError("the broker needs unix sockets")
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as conn:
        conn.settimeout(5)
        conn.connect(config.socket_path)
    found = _docker("image", "inspect", "--format", "ok", config.image)
    if found.returncode != 0:
        raise SystemExit(found.stderr.strip())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = Config.from_env(os.environ)
    if "--check" in sys.argv[1:]:
        check(config)
        return
    broker = Broker(config)
    # As a container's PID 1 it gets no default action for SIGTERM.
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda *_: broker.closing.set())
    broker.serve()


if __name__ == "__main__":
    main()
