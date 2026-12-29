"""Broker mode end to end on unix sockets, against a fake `docker`: the real
broker process, the real client and `sandbox_runner`. The fake runs the
"container's" argv as a child process in the volume subdirectory."""

import asyncio
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from studio_api import sandbox_broker, sandbox_client, sandbox_runner
from studio_api.agent import sandbox as agent_sandbox
from studio_api.sandbox_runner import Launch, SandboxUnavailable, resolve_launch
from studio_api.settings import Settings

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="Windows Python has no AF_UNIX/send_fds"
)

VOLUME = "brk_workspaces"

FAKE_DOCKER = r'''
import json, os, signal, subprocess, sys, threading, time
from pathlib import Path

state, volume = Path(os.environ["FAKE_STATE"]), Path(os.environ["FAKE_VOLUME"])
containers = state / "containers"
args = sys.argv[1:]
with (state / "calls").open("a") as log:
    log.write(json.dumps(args) + "\n")

if args[0] in ("rm", "ps") and (state / "hang").exists():
    time.sleep(600)
if args[0] == "rm" and (state / "stuck").exists():
    sys.exit(1)

def value(flag):
    return args[args.index(flag) + 1]

def relay(source, fd):
    while chunk := os.read(source.fileno(), 65536):
        while chunk:
            chunk = chunk[os.write(fd, chunk):]

if args[0] == "run":
    name, image = value("--name"), os.environ["FAKE_IMAGE"]
    mount = dict(part.split("=", 1) for part in value("--mount").split(","))
    time.sleep(float(os.environ.get("FAKE_CREATE_DELAY", "0")))
    record = containers / name
    record.write_text(json.dumps({"label": value("--label"), "pid": None}))
    env = dict(args[i + 1].split("=", 1) for i, a in enumerate(args) if a == "-e")
    command = args[args.index(image) + 1:]
    child = subprocess.Popen(
        [sys.executable, *command[1:]], cwd=volume / mount["volume-subpath"],
        env={**env, "PATH": os.environ["PATH"]}, start_new_session=True,
        stdin=None if "-i" in args else subprocess.DEVNULL,
        # As with a real container, only the client holds the caller's pipes.
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    relays = [
        threading.Thread(target=relay, args=pair, daemon=True)
        for pair in ((child.stdout, 1), (child.stderr, 2))
    ]
    for thread in relays:
        thread.start()
    record.write_text(json.dumps({"label": value("--label"), "pid": child.pid}))
    code = child.wait()
    for thread in relays:
        thread.join()
    record.unlink(missing_ok=True)
    sys.exit(137 if code < 0 else code)
elif args[0] == "rm":
    record = containers / args[-1]
    if record.exists():
        pid = json.loads(record.read_text() or "{}").get("pid")
        record.unlink(missing_ok=True)
        if pid:
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        print(args[-1])
elif args[0] == "ps":
    kind, wanted = value("--filter").split("=", 1)
    for record in containers.iterdir():
        if kind == "name" and wanted == f"^/{record.name}$":
            print(record.name)
        elif kind == "label" and json.loads(record.read_text())["label"] == wanted:
            print(record.name)
'''


def wait_for(condition: Callable[[], object], timeout: float = 20) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


class Harness:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.state = root / "state"
        self.volume = root / "volume"
        self.socket = str(root / "b.sock")
        self.broker: subprocess.Popen[bytes] | None = None
        (self.state / "containers").mkdir(parents=True)
        self.volume.mkdir()
        (root / "bin").mkdir()
        fake = root / "bin" / "docker"
        fake.write_text(f"#!{sys.executable}\n{FAKE_DOCKER}")
        fake.chmod(0o755)

    def start(self, *, patch: str = "", **env: str) -> None:
        """`patch`: statements run on the broker module (`b`) before it starts."""
        source = Path(sandbox_broker.__file__).parents[1]
        module = ["-m", "studio_api.sandbox_broker"]
        if patch:
            module = ["-c", f"import studio_api.sandbox_broker as b\n{patch}\nb.main()"]
        self.log = self.root / "broker.log"
        self.broker = subprocess.Popen(
            [sys.executable, *module],
            stderr=self.log.open("ab"),
            env={
                "PATH": f"{self.root / 'bin'}{os.pathsep}{os.environ['PATH']}",
                "PYTHONPATH": str(source),
                "FAKE_STATE": str(self.state),
                "FAKE_VOLUME": str(self.volume),
                "FAKE_IMAGE": "img:test",
                "STUDIO_SANDBOX_BROKER_SOCKET": self.socket,
                "STUDIO_SANDBOX_WORKSPACES_VOLUME": VOLUME,
                "STUDIO_SANDBOX_IMAGE": "img:test",
                **env,
            },
            start_new_session=True,
        )
        wait_for(self._listening)

    def _listening(self) -> bool:
        assert self.broker is not None and self.broker.poll() is None, "the broker exited"
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as conn:
            return conn.connect_ex(self.socket) == 0

    def stop(self, number: int = signal.SIGTERM) -> None:
        assert self.broker is not None
        if number == signal.SIGTERM:
            self.broker.send_signal(number)
        else:
            # Like its container dying: the docker clients go too. The fake
            # "containers" have their own sessions, and stay.
            os.killpg(self.broker.pid, number)
        self.broker.wait(timeout=30)

    def containers(self) -> list[str]:
        return sorted(p.name for p in (self.state / "containers").iterdir())

    def calls(self, command: str) -> list[list[str]]:
        log = self.state / "calls"
        lines = log.read_text().splitlines() if log.exists() else []
        return [call for call in map(json.loads, lines) if call[0] == command]

    def add_container(self, name: str, volume: str) -> None:
        record = {"label": f"{sandbox_broker.LABEL}={volume}", "pid": None}
        (self.state / "containers" / name).write_text(json.dumps(record))

    def launch(self, code: str) -> tuple[Path, Launch]:
        workspace = Path(tempfile.mkdtemp(dir=self.volume))
        (workspace / "script.py").write_text(code)
        return workspace, resolve_launch(workspace, [sys.executable, "script.py"])


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch) -> Iterator[Harness]:
    # Not tmp_path: a unix socket path must stay under 108 bytes.
    root = Path(tempfile.mkdtemp(prefix="brk"))
    h = Harness(root)
    settings = Settings(
        sandbox_mode="broker", sandbox_broker_socket=h.socket,
        sandbox_workspace_root=str(h.volume),
    )
    monkeypatch.setattr(sandbox_runner, "get_settings", lambda: settings)
    yield h
    if h.broker is not None and h.broker.poll() is None:
        h.stop()
    shutil.rmtree(root, ignore_errors=True)


def _name() -> str:
    return f"studio-sandbox-{uuid.uuid4().hex}"


def _send(harness: Harness, message: object, fds: int = 3) -> dict[str, Any]:
    data = message if isinstance(message, bytes) else json.dumps(message).encode()
    with (
        open(os.devnull, "r+b") as null,
        socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as conn,
    ):
        conn.settimeout(20)
        conn.connect(harness.socket)
        if fds:
            socket.send_fds(conn, [data], [null.fileno()] * fds)
        else:
            conn.send(data)
        reply: dict[str, Any] = json.loads(conn.recv(65536))
        return reply


def _request(**changes: object) -> dict[str, object]:
    request: dict[str, object] = {
        "op": "run", "name": _name(), "workspace": "ws", "argv": ["python", "x.py"], "env": {},
    }
    return {**request, **changes}


BAD = {
    "not json": b"{",
    "not an object": [1],
    "deeply nested": b"[" * 30000,
    "too large": b" " * (sandbox_broker.MAX_REQUEST_BYTES + 100),
    "unknown op": _request(op="exec"),
    "unhashable op": _request(op=[]),
    "unknown key": _request(image="alpine"),
    "name prefix only": _request(name="studio-sandbox-x"),
    "name with newline": _request(name=_name() + "\n"),
    "no workspace": _request(workspace=None),
    "workspace path": _request(workspace="a/b"),
    "workspace parent": _request(workspace=".."),
    "workspace here": _request(workspace="."),
    "workspace flag": _request(workspace="-v"),
    "workspace mount option": _request(workspace="a,src=/"),
    "argv empty": _request(argv=[]),
    "argv string": _request(argv="python x.py"),
    "argv other program": _request(argv=["sh", "-c", "id"]),
    "argv nul": _request(argv=["python", "a\0b"]),
    "argv number": _request(argv=["python", 1]),
    "argv surrogate": _request(argv=["python", "\ud800"]),
    "env name": _request(env={"A=B": "c"}),
    "env value": _request(env={"A": "\0"}),
    "env list": _request(env=["A=B"]),
    "stdin": _request(stdin=1),
}


def test_bad_requests_are_refused_and_leak_no_descriptor(harness: Harness) -> None:
    harness.start()
    assert harness.broker is not None
    descriptors = Path(f"/proc/{harness.broker.pid}/fd")
    time.sleep(0.3)
    before = len(list(descriptors.iterdir()))
    accepted = {label for label, message in BAD.items() if "error" not in _send(harness, message)}
    assert not accepted
    for fds in (0, 2):
        assert _send(harness, _request(), fds=fds) == {"error": "wrong number of descriptors"}
    assert "error" in _send(harness, {"op": "remove", "name": _name()}, fds=3)
    assert "error" in _send(harness, {"op": "remove", "name": "studio-dev-postgres-1"}, fds=0)
    wait_for(lambda: len(list(descriptors.iterdir())) == before)
    assert not harness.calls("run") and not harness.calls("rm")


def test_the_docker_command_is_fixed_by_the_broker(harness: Harness) -> None:
    harness.start(STUDIO_SANDBOX_CONTAINER_RUNTIME="runsc", STUDIO_SANDBOX_MEMORY_LIMIT="1g")
    workspace, launch = harness.launch("print(1)")
    assert sandbox_runner.run(launch, timeout=30).returncode == 0
    name = launch.container_name
    assert harness.calls("run") == [[
        "run", "--rm",
        "--name", name,
        "--pull", "never",
        "--runtime", "runsc",
        "--network", "none",
        "--memory", "1g",
        "--memory-swap", "1g",
        "--cpus", "2",
        "--pids-limit", "512",
        "--user", "10001:10001",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--read-only",
        "--tmpfs", "/tmp:rw,nosuid,nodev,mode=1777,size=512m",
        "--label", f"studio.sandbox.volume={VOLUME}",
        "--mount",
        f"type=volume,src={VOLUME},dst=/workspace,volume-subpath={workspace.name}",
        "-w", "/workspace",
        "-e", "HOME=/tmp",
        "-e", "USER=sandbox",
        "-e", "XDG_CACHE_HOME=/tmp/.cache",
        "-e", "MPLCONFIGDIR=/tmp/matplotlib",
        "-e", "NUMBA_CACHE_DIR=/tmp/numba",
        "-e", "TORCH_HOME=/tmp/torch",
        "img:test", "python", "script.py",
    ]]


def test_a_model_server_gets_the_memory_the_broker_sets_for_one(harness: Harness) -> None:
    harness.start(
        STUDIO_SANDBOX_MEMORY_LIMIT="4g", STUDIO_SANDBOX_SERVE_MEMORY_LIMIT="768m"
    )
    workspace, _ = harness.launch("print(1)")
    launch = sandbox_runner.resolve_launch(
        workspace, [sys.executable, "script.py"], serving=True
    )
    assert sandbox_runner.run(launch, timeout=30).returncode == 0
    (argv,) = harness.calls("run")
    assert argv[argv.index("--memory") + 1] == argv[argv.index("--memory-swap") + 1] == "768m"
    assert "-i" in argv


def test_output_and_exit_code_come_back(harness: Harness) -> None:
    harness.start()
    _, launch = harness.launch(
        "import sys\nprint('out')\nprint('err', file=sys.stderr)\nsys.exit(3)"
    )
    proc = sandbox_runner.run(launch, timeout=30)
    assert (proc.returncode, proc.stdout, proc.stderr) == (3, "out\n", "err\n")


def test_stdin_is_passed_only_when_asked_for(harness: Harness) -> None:
    harness.start()
    for wanted, echoed in ((False, ""), (True, "typed")):
        _, launch = harness.launch("import sys\nsys.stdout.write(sys.stdin.read())")
        request = json.loads(launch.extra_env[sandbox_client.REQUEST_VAR])
        launch.extra_env[sandbox_client.REQUEST_VAR] = json.dumps({**request, "stdin": wanted})
        proc = subprocess.run(
            launch.argv, env=launch.env(), input="typed", capture_output=True, text=True,
            timeout=30,
        )
        assert proc.stdout == echoed, proc.stderr


def _popen(launch: Launch) -> "subprocess.Popen[str]":
    return subprocess.Popen(
        launch.argv, env=launch.env(), text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )


SLEEP = "import time\nopen('started', 'w').close()\ntime.sleep(120)\n"


def test_both_pipes_stream_before_the_exit_and_then_close(harness: Harness) -> None:
    harness.start()
    workspace, launch = harness.launch(
        "import os, sys, time\n"
        "print('out', flush=True)\n"
        "print('err', file=sys.stderr, flush=True)\n"
        "while not os.path.exists('go'):\n"
        "    time.sleep(0.02)\n"
    )
    with _popen(launch) as process:
        assert process.stdout is not None and process.stderr is not None
        assert (process.stdout.readline(), process.stderr.readline()) == ("out\n", "err\n")
        assert process.poll() is None
        (workspace / "go").touch()
        assert process.communicate(timeout=30) == ("", "")
        assert process.returncode == 0


def test_a_killed_client_takes_its_container_with_it(harness: Harness) -> None:
    harness.start()
    workspace, launch = harness.launch(SLEEP)
    with _popen(launch) as process:
        wait_for((workspace / "started").exists)
        assert harness.containers() == [launch.container_name]
        process.kill()
        wait_for(lambda: not harness.containers())


def test_timeout_returns_with_the_container_already_gone(harness: Harness) -> None:
    harness.start()
    workspace, launch = harness.launch(SLEEP)
    with pytest.raises(subprocess.TimeoutExpired):
        sandbox_runner.run(launch, timeout=3)
    assert (workspace / "started").exists()
    assert not harness.containers()


def test_remove_wins_against_a_run_that_is_still_starting(harness: Harness) -> None:
    harness.start(FAKE_CREATE_DELAY="1")
    workspace, launch = harness.launch(SLEEP)
    with _popen(launch) as process:
        wait_for(lambda: harness.calls("run"))
        assert not harness.containers()  # not created yet
        sandbox_runner.remove_container(launch)
        assert not harness.containers()
        _, stderr = process.communicate(timeout=30)
    assert process.returncode == 137, stderr
    time.sleep(1.5)
    assert not harness.containers()


def test_a_run_that_arrives_after_its_remove_never_starts(harness: Harness) -> None:
    harness.start()
    _, launch = harness.launch(SLEEP)
    sandbox_runner.remove_container(launch)
    with pytest.raises(SandboxUnavailable, match="already used"):
        sandbox_runner.run(launch, timeout=30)
    assert not harness.calls("run")


async def test_stop_is_not_delayed_by_a_full_pipe(harness: Harness) -> None:
    harness.start()
    workspace, launch = harness.launch(
        "import sys\nopen('started', 'w').close()\nwhile True:\n    sys.stdout.write('x' * 4096)\n"
    )
    process = await asyncio.create_subprocess_exec(
        *launch.argv, env=launch.env(), stdout=asyncio.subprocess.PIPE
    )
    await asyncio.to_thread(wait_for, (workspace / "started").exists)
    await asyncio.sleep(1)  # nobody reads: the pipe fills
    await asyncio.wait_for(sandbox_runner.stop(process, launch), 8)
    assert process.returncode is not None
    assert not harness.containers()
    assert process.stdout is not None
    await asyncio.wait_for(process.stdout.read(), 10)  # and it does end


@pytest.mark.parametrize("signame", ["SIGTERM", "SIGKILL"])
def test_a_broker_that_dies_mid_run_is_a_clean_error(harness: Harness, signame: str) -> None:
    harness.start()
    workspace, launch = harness.launch(
        "import sys, time\n"
        "sys.stderr.write('partial line')\n"
        "sys.stderr.flush()\n"
        "open('started', 'w').close()\n"
        "time.sleep(120)\n"
    )
    failures: list[BaseException] = []

    def _run() -> None:
        try:
            sandbox_runner.run(launch, timeout=60)
        except BaseException as exc:
            failures.append(exc)

    thread = threading.Thread(target=_run)
    thread.start()
    wait_for((workspace / "started").exists)
    harness.stop(getattr(signal, signame))
    thread.join(30)
    assert [type(f) for f in failures] == [SandboxUnavailable]
    assert str(failures[0]).startswith(sandbox_client.ERROR_PREFIX)
    if signame == "SIGKILL":
        assert harness.containers() == [launch.container_name]  # nobody left to remove it
        harness.start()
    assert not harness.containers()


def test_startup_removes_this_volumes_leftovers_and_no_others(harness: Harness) -> None:
    mine, theirs, unlabelled = _name(), _name(), _name()
    harness.add_container(mine, VOLUME)
    harness.add_container(theirs, VOLUME + "_other")
    harness.add_container(unlabelled, "")
    harness.start()
    assert harness.containers() == sorted([theirs, unlabelled])


def _waiting(harness: Harness, launch: Launch) -> bool:
    return f"{launch.container_name} waits" in harness.log.read_text()


def test_at_the_limit_a_run_waits_for_its_turn(harness: Harness) -> None:
    harness.start(STUDIO_SANDBOX_MAX_CONCURRENT="1")
    workspace, first = harness.launch(SLEEP)
    _, second = harness.launch("print(2)")
    with _popen(first) as running:
        wait_for((workspace / "started").exists)
        with _popen(second) as queued:
            wait_for(lambda: _waiting(harness, second))
            assert queued.poll() is None and len(harness.calls("run")) == 1
            sandbox_runner.remove_container(first)  # never refused
            assert running.wait(30) == 137
            assert queued.communicate(timeout=30) == ("2\n", "")


@pytest.mark.parametrize("how", ["disconnect", "remove", "shutdown"])
def test_a_waiting_run_gives_up_its_place(harness: Harness, how: str) -> None:
    harness.start(STUDIO_SANDBOX_MAX_CONCURRENT="1")
    workspace, first = harness.launch(SLEEP)
    _, second = harness.launch("print(2)")
    with _popen(first) as running:
        wait_for((workspace / "started").exists)
        with _popen(second) as queued:
            wait_for(lambda: _waiting(harness, second))
            if how == "disconnect":
                queued.kill()
            elif how == "remove":
                sandbox_runner.remove_container(second)
                assert queued.wait(30) == 137
            else:
                harness.stop()
                assert "shutting down" in queued.communicate(timeout=30)[1]
                assert not harness.containers()
                return
            sandbox_runner.remove_container(first)
            running.wait(30)
        _, third = harness.launch("print(3)")
        assert sandbox_runner.run(third, timeout=30).stdout == "3\n"
    assert len(harness.calls("run")) == 2  # the second never started


def test_waiting_runs_cannot_keep_remove_out(harness: Harness) -> None:
    harness.start(
        STUDIO_SANDBOX_MAX_CONCURRENT="1", patch="b._MAX_WAITING = 2\nb._SPARE_CONNECTIONS = 2"
    )
    workspace, first = harness.launch(SLEEP)
    waiting = [harness.launch("print(2)")[1] for _ in range(2)]
    with _popen(first) as running:
        wait_for((workspace / "started").exists)
        queued = [_popen(launch) for launch in waiting]
        wait_for(lambda: all(_waiting(harness, launch) for launch in waiting))
        _, extra = harness.launch("print(4)")
        with pytest.raises(SandboxUnavailable, match="already waiting"):
            sandbox_runner.run(extra, timeout=30)
        sandbox_runner.remove_container(first)
        assert running.wait(30) == 137
        for process in queued:
            with process:
                assert process.communicate(timeout=30)[0] == "2\n"


def test_a_slot_is_not_freed_while_the_container_is_still_there(harness: Harness) -> None:
    harness.start(STUDIO_SANDBOX_MAX_CONCURRENT="1")
    workspace, first = harness.launch(SLEEP)
    _, second = harness.launch("print(2)")
    with _popen(first) as running:
        wait_for((workspace / "started").exists)
        (harness.state / "stuck").touch()  # `rm` does nothing
        running.kill()
    with _popen(second) as queued:
        time.sleep(7)
        assert queued.poll() is None and harness.containers() == [first.container_name]
        (harness.state / "stuck").unlink()
        assert queued.communicate(timeout=30)[0] == "2\n"


def test_a_hung_docker_does_not_hang_the_shutdown(harness: Harness) -> None:
    harness.start()
    workspace, launch = harness.launch(SLEEP)
    with _popen(launch) as process:
        wait_for((workspace / "started").exists)
        (harness.state / "hang").touch()  # `rm` and `ps` never return
        started = time.monotonic()
        assert harness.broker is not None
        harness.broker.send_signal(signal.SIGTERM)
        assert harness.broker.wait(timeout=44) == 0  # the compose grace period is 45s
        assert time.monotonic() - started < 40
        assert "gave up removing" in harness.log.read_text()
        process.kill()
    (harness.state / "hang").unlink()


async def test_agent_snippets_get_a_workspace_the_broker_can_mount(harness: Harness) -> None:
    harness.start()
    result = await agent_sandbox.run_sandboxed("print(INPUTS['n'] + 1)", {"n": 1})
    assert (result.ok, result.stdout) == (True, "2\n"), result.stderr
    assert not list(harness.volume.iterdir())


def test_a_silent_client_blocks_nobody(harness: Harness) -> None:
    harness.start()
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as silent:
        silent.connect(harness.socket)
        _, launch = harness.launch("print(1)")
        assert sandbox_runner.run(launch, timeout=4).stdout == "1\n"
        silent.settimeout(20)
        assert silent.recv(100) == b""  # and it is dropped


def test_an_unreachable_broker_is_reported_as_such(harness: Harness) -> None:
    Path(harness.socket).touch()  # there, but nobody is listening
    _, launch = harness.launch("print(1)")
    with pytest.raises(SandboxUnavailable, match="cannot talk to the sandbox broker"):
        sandbox_runner.run(launch, timeout=30)
