"""Inference runtime (FR-13.3).

Serves predictions from a build's exported TorchScript artifact. User code wrote
that artifact, and loading it can run `torch.from_file` on any file the process
can open, so it is never loaded here: each build gets a long-lived sandbox
process (`serve_script.py`, through `sandbox_runner`), cached by build id and
asked one request at a time over its stdin and stdout. Treat whatever comes back
as hostile. This is the managed-endpoint serving seam; per-endpoint containers
(ADR-7) replace this module without touching the API surface.

Each API process has its own cache, of at most `serving_max_models` sandboxes."""

import asyncio
import contextlib
import json
import logging
import math
import queue
import secrets
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from pathlib import Path
from typing import Any, cast

from botocore.exceptions import BotoCoreError

from studio_api import sandbox_runner
from studio_api.deploy.serve_script import SERVE_SCRIPT
from studio_api.errors import ApiError
from studio_api.settings import get_settings
from studio_api.storage import service as storage

logger = logging.getLogger("studio.serving")

# Above what the 25 MB request limit in front of the API can turn into.
MAX_REQUEST_BYTES = 64 * 1024 * 1024
# A reply of nothing but empty lists this size takes some 200 MB and a few
# seconds to check.
MAX_REPLY_BYTES = 8 * 1024 * 1024
_MAX_DEPTH = 8  # of a model's output
_MAX_WAITERS = 64  # requests queued for one model
_STDERR_KEPT = 4096
# float32 rounds anything from here up to infinity.
_FLOAT32_OVERFLOW = float(2**128 - 2**103)

# Blocking work for the model processes. Its own threads: hung models must not
# take those the rest of the API uses.
_threads = ThreadPoolExecutor(max_workers=32, thread_name_prefix="serving")

# How long the last `predict` of this task waited for a model process to start.
# Not the model's latency: the alerts on that would fire on every cold start.
start_wait_seconds: ContextVar[float] = ContextVar("start_wait_seconds", default=0.0)


class ModelFailed(RuntimeError):
    """The model, or the process holding it, failed: the caller gets a plain 500.
    The message is for the log only."""


class _Died(Exception):
    """The process was gone before the request was sent: safe to ask a new one."""


class _Retired(Exception):
    """The server left the cache while the request waited for it: it queues again."""


def _unavailable(detail: str) -> ApiError:
    # The detail can name host paths, and this route is public.
    logger.warning("no model server: %s", detail)
    return ApiError(
        "sandbox.unavailable", "The model server is unavailable. Try again shortly.", 503
    )


def _timed_out() -> ApiError:
    return ApiError("sandbox.timeout", "The model did not answer in time.", 500)


class _Server:
    """One sandbox process holding one model. Its methods block."""

    def __init__(self) -> None:
        self.vocab_size: int | None = None
        # Event loop side.
        self.lock = asyncio.Lock()  # one request at a time
        self.users = 0
        self.retired = False
        self.cached_at = 0.0
        self.idle_timer: asyncio.TimerHandle | None = None
        # Thread side.
        self._lifecycle = threading.Lock()
        self._stopping = threading.Event()
        self._closed = False
        self._process: subprocess.Popen[bytes] | None = None
        self._launch: sandbox_runner.Launch | None = None
        self._workspace: contextlib.AbstractContextManager[Path] | None = None
        self._lines: queue.Queue[bytes] = queue.Queue(2)
        self._stderr = bytearray()
        self._readers: list[threading.Thread] = []

    @property
    def alive(self) -> bool:
        return (
            not self._stopping.is_set()
            and self._process is not None
            and self._process.poll() is None
        )

    def start(self, torchscript_key: str, deadline: float) -> None:
        try:
            with self._lifecycle:
                if self._closed:  # shut down before it began
                    raise sandbox_runner.SandboxUnavailable("the API is shutting down")
                self._spawn(torchscript_key, deadline)
            ready = self._reply(deadline)
            size = ready.get("vocab_size")
            if ready.get("ready") is not True or not (
                size is None or (type(size) is int and 0 <= size < 2**63)
            ):
                raise ModelFailed("bad ready line from the model process")
            self.vocab_size = size
        except TimeoutError as exc:
            self.close()
            raise _unavailable("the model process did not start in time") from exc
        except (sandbox_runner.SandboxUnavailable, BotoCoreError) as exc:
            self.close()
            raise _unavailable(str(exc)) from exc
        except BaseException:
            self.close()
            raise

    def _spawn(self, torchscript_key: str, deadline: float) -> None:
        settings = get_settings()
        self._workspace = sandbox_runner.workspace()
        directory = self._workspace.__enter__()
        _download(torchscript_key, directory / "model.ts", deadline)
        (directory / "serve.py").write_text(SERVE_SCRIPT, encoding="utf-8")
        limits = (
            settings.serving_start_timeout_seconds,
            settings.serving_timeout_seconds + 5,
            MAX_REPLY_BYTES,
        )
        self._launch = sandbox_runner.resolve_launch(
            directory, [sys.executable, "serve.py", *map(str, limits)], serving=True
        )
        self._process = subprocess.Popen(
            self._launch.argv, cwd=self._launch.cwd, env=self._launch.env(),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        if self._stopping.is_set():  # shut down while starting
            raise sandbox_runner.SandboxUnavailable("the API is shutting down")
        for target in (self._read_replies, self._read_stderr):
            self._readers.append(threading.Thread(target=target, daemon=True))
            self._readers[-1].start()

    def _read_replies(self) -> None:
        assert self._process is not None and self._process.stdout is not None
        line = b"\n"
        while line.endswith(b"\n"):  # not at EOF, nor past the size limit
            line = self._process.stdout.readline(MAX_REPLY_BYTES + 1)
            while not self._stopping.is_set():
                try:
                    self._lines.put(line, timeout=0.2)
                    break
                except queue.Full:
                    continue
            else:
                return

    def _read_stderr(self) -> None:
        assert self._process is not None and self._process.stderr is not None
        # read1 (not in the IO[bytes] type) returns what there is.
        read = cast(Any, self._process.stderr).read1
        with contextlib.suppress(OSError, ValueError):
            while chunk := read(65536):
                self._stderr += chunk
                del self._stderr[:-_STDERR_KEPT]

    def _reply(self, deadline: float) -> dict[str, Any]:
        """The next line, as an object. Raises TimeoutError, SandboxUnavailable
        or ModelFailed."""
        try:
            line = self._lines.get(timeout=max(0.0, deadline - time.monotonic()))
        except queue.Empty:
            raise TimeoutError from None
        if not line.endswith(b"\n"):
            if len(line) > MAX_REPLY_BYTES:
                raise ModelFailed("the model's reply is too large")
            raise self._exit_error(deadline)
        try:
            reply = json.loads(line)
        except (ValueError, RecursionError) as exc:
            raise ModelFailed(f"the model process wrote something else: {line[:200]!r}") from exc
        if not isinstance(reply, dict):
            raise ModelFailed("the model's reply is not an object")
        return reply

    def _exit_error(self, deadline: float) -> Exception:
        assert self._process is not None and self._launch is not None
        try:
            code = self._process.wait(5)
        except subprocess.TimeoutExpired:
            return ModelFailed("the model process closed its output")
        if time.monotonic() >= deadline:
            return TimeoutError()
        for thread in self._readers[1:]:
            thread.join(2)
        stderr = self._stderr.decode(errors="replace")
        if failure := sandbox_runner.launch_failure(self._launch, code, stderr):
            return sandbox_runner.SandboxUnavailable(failure)
        return ModelFailed(f"the model process exited with {code}: {stderr[-2000:]}")

    def exchange(self, request: dict[str, Any], timeout: float) -> dict[str, Any]:
        """One request, one reply. Anything else that happens ends the process."""
        process = self._process
        assert process is not None and process.stdin is not None
        # Output nobody asked for would be taken for the next reply.
        if not self.alive or not self._lines.empty():
            self._kill()
            raise _Died
        request_id = secrets.token_hex(16)
        payload = json.dumps({"id": request_id, **request}, separators=(",", ":"))
        deadline = time.monotonic() + timeout
        expired = threading.Event()

        def expire() -> None:
            expired.set()  # before the kill, whose end of file is not a crash
            self._kill()

        # A model that stops reading would block the write: killing ends it.
        watchdog = threading.Timer(timeout, expire)
        watchdog.start()
        try:
            try:
                process.stdin.write(payload.encode() + b"\n")
                process.stdin.flush()
            except OSError as exc:
                raise self._exit_error(deadline) from exc
            reply = self._reply(deadline)
            if reply.pop("id", None) != request_id:
                raise ModelFailed("the reply is not to this request")
            return reply
        except BaseException as exc:
            self._kill()
            if expired.is_set() or isinstance(exc, TimeoutError):
                raise _timed_out() from None
            if isinstance(exc, sandbox_runner.SandboxUnavailable):
                raise _unavailable(str(exc)) from exc
            raise
        finally:
            watchdog.cancel()

    def _kill(self) -> None:
        self._stopping.set()
        if self._process is not None:
            with contextlib.suppress(OSError):
                self._process.kill()

    def close(self) -> None:
        """Kill the process, remove its container and workspace. Never raises."""
        self._kill()
        with self._lifecycle:
            if self._closed:
                return
            self._closed = True
            try:
                if self._process is not None:
                    assert self._launch is not None
                    sandbox_runner.remove_container(self._launch)
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        self._process.wait(10)
                    for thread in self._readers:
                        thread.join(2)
                    for pipe in (self._process.stdin, self._process.stdout, self._process.stderr):
                        # A reader still stuck in a pipe holds its lock.
                        if pipe is not None and not any(t.is_alive() for t in self._readers):
                            with contextlib.suppress(OSError):
                                pipe.close()
                if self._workspace is not None:
                    self._workspace.__exit__(None, None, None)
            except Exception:
                logger.warning("could not clean up a model process", exc_info=True)


def _download(torchscript_key: str, dest: Path, deadline: float) -> None:
    """Fetch the artifact, giving up at `deadline`: a stalled connection fails in
    seconds (`bounded_s3`), a slow one between two chunks."""
    body = storage.bounded_s3().get_object(Bucket="exports", Key=torchscript_key)["Body"]
    with contextlib.closing(body), dest.open("wb") as file:
        for chunk in body.iter_chunks(1024 * 1024):
            if time.monotonic() >= deadline:
                raise TimeoutError
            file.write(chunk)


# build_id -> its server, least recently used first.
_cache: OrderedDict[uuid.UUID, _Server] = OrderedDict()
_loading: dict[uuid.UUID, "asyncio.Task[_Server]"] = {}  # loads in flight
# Every one that holds a slot, from before it starts until it is closed.
_servers: set[_Server] = set()
_waiters: deque[object] = deque()  # loads waiting for a slot, in order of arrival
_generation = 0  # moved by close_all: loads still waiting give up


def _load(server: _Server, torchscript_key: str, deadline: float) -> None:
    try:
        server.start(torchscript_key, deadline)
    except BaseException:
        _servers.discard(server)
        raise


def _close(server: _Server) -> None:
    server.close()
    _servers.discard(server)


def _retire(server: _Server) -> None:
    """Close a server that left the cache, once nobody is using it."""
    server.retired = True
    if server.idle_timer is not None:
        server.idle_timer.cancel()
    if not server.users:
        _threads.submit(_close, server)


def _drop(build_id: uuid.UUID, server: _Server) -> None:
    if _cache.get(build_id) is server:
        del _cache[build_id]
        _retire(server)


def _expire(build_id: uuid.UUID, server: _Server) -> None:
    if not server.users:
        _drop(build_id, server)  # or it would hold a sandbox slot for ever


def _rest(build_id: uuid.UUID, server: _Server) -> None:
    """Start the idle clock."""
    if server.idle_timer is not None:
        server.idle_timer.cancel()
    server.idle_timer = asyncio.get_running_loop().call_later(
        get_settings().serving_idle_seconds, _expire, build_id, server
    )


def _make_room() -> None:
    """Retire one server, unless enough are already on their way out for all who
    wait: the least recently used idle one, else the least recently used busy
    one, which finishes the request on its pipes and closes. Those still waiting
    for it queue again."""
    if sum(server.retired for server in list(_servers)) >= len(_waiters):
        return
    idle = (key for key, server in _cache.items() if not server.users)
    victim = next(idle, next(iter(_cache), None))
    # Not yet if it was only just loaded: the requests that waited for it have
    # still to claim it.
    if victim is not None and time.monotonic() - _cache[victim].cached_at >= 0.1:
        _drop(victim, _cache[victim])


async def _slot(deadline: float) -> _Server:
    """A new server, counted against the limit from here on. First come, first
    served: without that, builds that are always busy would keep the others out."""
    ticket, generation = object(), _generation
    _waiters.append(ticket)
    try:
        while generation == _generation:
            if _waiters[0] is ticket:
                if len(_servers) < get_settings().serving_max_models:
                    server = _Server()
                    _servers.add(server)
                    return server
                _make_room()
            if time.monotonic() >= deadline:
                raise _unavailable("every model server of this process is busy")
            await asyncio.sleep(0.05)
        raise _unavailable("the API is shutting down")
    finally:
        _waiters.remove(ticket)


async def _start(torchscript_key: str, deadline: float) -> _Server:
    deadline = min(deadline, time.monotonic() + get_settings().serving_start_timeout_seconds)
    server = await _slot(deadline)
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(_threads, _load, server, torchscript_key, deadline)
    return server


async def _load_module(build_id: uuid.UUID, torchscript_key: str, deadline: float) -> _Server:
    cached = _cache.get(build_id)
    if cached is not None:
        if cached.alive:
            _cache.move_to_end(build_id)
            return cached
        _drop(build_id, cached)  # crashed or killed: start over

    # Requests for the same build share one load; other builds don't wait for it.
    task = _loading.get(build_id)
    if task is None:
        task = asyncio.create_task(_start(torchscript_key, deadline))
        _loading[build_id] = task
        task.add_done_callback(lambda done: _loaded(build_id, done))
    # Shielded: one caller going away must not cancel the others' load.
    return await asyncio.shield(task)


def _loaded(build_id: uuid.UUID, task: "asyncio.Task[_Server]") -> None:
    _loading.pop(build_id, None)
    if task.cancelled() or task.exception() is not None:
        return  # not cached: the next request tries again
    task.result().cached_at = time.monotonic()
    _cache[build_id] = task.result()
    _rest(build_id, task.result())


async def _ask(
    build_id: uuid.UUID,
    server: _Server,
    request: dict[str, Any],
    deadline: float,
    sent: asyncio.Event,
) -> dict[str, Any]:
    """One exchange, in a task of its own: a caller that goes away must not let
    the next request in while this one is still on the pipes."""
    timeout = get_settings().serving_timeout_seconds
    try:
        if server.users > _MAX_WAITERS:
            raise _unavailable("too many requests are waiting for this model")
        try:
            wait = min(timeout, max(0.0, deadline - time.monotonic()))
            await asyncio.wait_for(server.lock.acquire(), wait)
        except TimeoutError:
            raise _unavailable("the model is busy") from None
        try:
            if server.retired:  # its slot is wanted: don't make that wait for us
                raise _Retired
            if time.monotonic() >= deadline:  # the caller has had its answer
                raise _unavailable("the model is busy")
            sent.set()
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(_threads, server.exchange, request, timeout)
        finally:
            if not server.alive:
                _drop(build_id, server)
            server.lock.release()
    finally:
        server.users -= 1
        if not server.users:
            if server.retired:
                _threads.submit(_close, server)
            else:
                _rest(build_id, server)


async def _forward(
    build_id: uuid.UUID, torchscript_key: str, request: dict[str, Any], deadline: float
) -> tuple[dict[str, Any], int | None]:
    """The model process's reply, and its vocabulary size. The caller stops
    waiting at `deadline`; a process only dies of its own, per-phase, limits."""
    deaths = 0
    while deaths < 3:
        started = time.monotonic()
        if started >= deadline:
            raise _unavailable("no time was left to ask a model server")
        try:
            server = await asyncio.wait_for(
                _load_module(build_id, torchscript_key, deadline), deadline - started
            )
        except TimeoutError:
            raise _unavailable("the model process did not start in time") from None
        finally:
            start_wait_seconds.set(start_wait_seconds.get() + time.monotonic() - started)
        if server.retired:
            continue  # evicted before we got to it: queue again (as for _Retired)
        server.users += 1
        if server.idle_timer is not None:
            server.idle_timer.cancel()
        sent = asyncio.Event()
        asked = asyncio.create_task(_ask(build_id, server, request, deadline, sent))
        # Retrieved here, as the caller may no longer be waiting for it.
        asked.add_done_callback(lambda done: done.cancelled() or done.exception())
        try:
            reply = await asyncio.wait_for(
                asyncio.shield(asked), max(0.0, deadline - time.monotonic())
            )
        except TimeoutError:
            if sent.is_set():
                raise _timed_out() from None
            raise _unavailable("the model is busy") from None
        except _Retired:
            continue
        except _Died:
            deaths += 1
            continue
        return reply, server.vocab_size
    raise ModelFailed("the model process does not stay up")


async def close_all() -> None:
    """Stop every model process (API shutdown)."""
    global _generation
    _generation += 1
    servers = list(_servers)
    for server in servers:
        if server.idle_timer is not None:
            server.idle_timer.cancel()
    loop = asyncio.get_running_loop()
    await asyncio.gather(*(loop.run_in_executor(_threads, _close, s) for s in servers))
    if _loading:
        await asyncio.wait(list(_loading.values()), timeout=10)
    for server in _cache.values():
        if server.idle_timer is not None:
            server.idle_timer.cancel()
    _cache.clear()
    _loading.clear()


def _sample_shape(
    inputs: Any, dtype: str, input_shape: list[int] | None
) -> tuple[list[int], list[float]]:
    """The batch's shape and values, or 422. It accepts what `torch.tensor` would
    have, without torch: the first row sets the width."""
    expected = f"Expected one sample of shape {input_shape}, or a batch of them."
    details = {"expected_shape": input_shape, "dtype": dtype}
    try:
        rows = inputs if inputs and isinstance(inputs[0], list) else [inputs]
        width = len(rows[0])
        if width and any(len(row) != width for row in rows):
            raise ValueError("ragged")
        values = [value for row in rows for value in row] if width else []
        if not all(isinstance(value, int | float) for value in values):
            raise TypeError("not a number")
        values = [float(value) for value in values]
    except (ValueError, TypeError, OverflowError) as exc:
        raise ApiError(
            "validation.failed",
            f"Inputs are not a rectangular array of numbers. {expected}",
            422,
            details,
        ) from exc
    limit = math.inf if dtype == "long" else _FLOAT32_OVERFLOW
    if not all(abs(value) < limit for value in values):  # False for NaN too
        raise ApiError(
            "validation.failed", f"Inputs must be finite numbers. {expected}", 422, details
        )
    if not values:  # a model may accept it, then argmax cannot
        raise ApiError("validation.failed", f"Inputs are empty. {expected}", 422, details)
    return [len(rows), width], values


def _depth(value: Any) -> int:
    depth = 0
    while isinstance(value, list) and depth < 5:
        depth += 1
        value = value[0] if value else None
    return depth


def _nested_sample_shape(
    inputs: Any, input_shape: list[int] | None
) -> tuple[list[int], list[float]]:
    """`_sample_shape` for inputs nested deeper than rows, as images are: the
    shape, batch included, and the values."""
    details = {"expected_shape": input_shape, "dtype": "float32"}
    sizes: list[int] = []
    probe = inputs
    while isinstance(probe, list) and len(sizes) < 5:
        sizes.append(len(probe))
        probe = probe[0] if probe else None
    try:
        if input_shape is None or len(sizes) not in (len(input_shape), len(input_shape) + 1):
            raise ValueError("wrong depth")
        level: list[Any] = [inputs]
        for size in sizes:
            if not all(isinstance(item, list) and len(item) == size for item in level):
                raise ValueError("ragged")
            level = [value for item in level for value in item]
        if not level or not all(
            isinstance(v, int | float) and abs(v) < _FLOAT32_OVERFLOW for v in level
        ):
            raise ValueError("not finite numbers")
    except (ValueError, TypeError) as exc:
        raise ApiError(
            "validation.failed",
            f"Expected one sample of shape {input_shape}, or a batch of them, holding "
            "finite numbers.",
            422,
            details,
        ) from exc
    batch = [] if len(sizes) > len(input_shape) else [1]
    return [*batch, *sizes], level


def _check_inputs(
    request: dict[str, Any], input_shape: list[int] | None
) -> tuple[list[int], list[float]]:
    inputs = request["inputs"]
    if inputs and isinstance(inputs[0], list) and inputs[0] and isinstance(inputs[0][0], list):
        shape, values = _nested_sample_shape(inputs, input_shape)
        # The model process only adds a batch dimension to a flat sample.
        if input_shape is not None and _depth(inputs) == len(input_shape):
            request["inputs"] = [inputs]
    else:
        shape, values = _sample_shape(inputs, request["dtype"], input_shape)
    # A number takes at most some 25 bytes: only a huge batch needs measuring.
    if len(values) * 25 > MAX_REQUEST_BYTES and len(json.dumps(request)) > MAX_REQUEST_BYTES:
        raise ApiError("validation.failed", "Inputs are too large.", 422)
    return shape, values


def _check_token_ids(values: list[float], vocab_size: int | None) -> None:
    """422 if the ids can't index the model's embedding. The vocabulary size is
    read off the loaded TorchScript module, so builds that predate this need no
    signature field. A valid id is never rejected."""
    # As torch casts to long: what does not fit becomes the smallest one.
    ids = [int(v) if -(2.0**63) <= v < 2.0**63 else -(2**63) for v in values]
    low, high = min(ids), max(ids)
    if low >= 0 and (vocab_size is None or high < vocab_size):
        return
    allowed = "not be negative" if vocab_size is None else f"be between 0 and {vocab_size - 1}"
    raise ApiError(
        "validation.failed", f"Token ids must {allowed}.", 422, {"vocab_size": vocab_size}
    )


def _non_finite() -> ApiError:
    # The model's fault, not the caller's, and unstorable as JSON.
    return ApiError(
        "model.non_finite_output", "The model produced NaN or infinity for this input.", 500
    )


def _shape(value: Any, depth: int = 0) -> list[int]:
    """The shape of a tensor's `tolist()`, checking that it is one."""
    if isinstance(value, list):
        if depth >= _MAX_DEPTH:
            raise ModelFailed("the model's output is nested too deeply")
        inner = [_shape(item, depth + 1) for item in value]
        if any(shape != inner[0] for shape in inner):
            raise ModelFailed("the model's output is not rectangular")
        return [len(value), *(inner[0] if inner else [])]
    if type(value) is float:
        if not math.isfinite(value):
            raise _non_finite()
    elif type(value) not in (int, bool) or not -(2**63) <= value < 2**63:
        raise ModelFailed("the model's output is not numbers")
    return []


def _result(reply: dict[str, Any]) -> dict[str, Any]:
    if set(reply) != {"output", "argmax", "probabilities"}:
        raise ModelFailed("the reply has the wrong fields")
    shape = _shape(reply["output"])
    argmax = reply["argmax"]
    # One answer per pixel or cell (serve_script.py): the output alone.
    if len(shape) >= 4 and argmax is None and reply["probabilities"] is None:
        return {key: reply[key] for key in ("output", "argmax", "probabilities")}
    consistent = _shape(reply["probabilities"]) == shape
    # An empty tensor's lists don't show its whole shape.
    if 0 not in shape:
        if argmax is None:
            consistent &= len(shape) < 2
        else:
            consistent &= len(shape) >= 2 and _shape(argmax) == shape[:-1]
    if not consistent:
        raise ModelFailed("the reply's fields do not fit each other")
    return {key: reply[key] for key in ("output", "argmax", "probabilities")}


async def predict(
    build_id: uuid.UUID,
    torchscript_key: str,
    inputs: list[Any],
    dtype: str = "float32",
    input_shape: list[int] | None = None,
) -> dict[str, Any]:
    """Run a forward pass. `inputs` is a single sample or a batch. `dtype`
    must match what the build was traced with — "long" for token-input
    (text) models, since the traced graph's first op (nn.Embedding) rejects
    anything else; "float32" for everything else.

    `input_shape` (one sample, no batch dimension) is only consulted once the
    inputs have failed, to tell a bad request (422) from a broken model: a
    model that accepts sizes other than the traced one keeps working."""
    start_wait_seconds.set(0.0)
    deadline = time.monotonic() + get_settings().serving_deadline_seconds
    request = {"dtype": dtype, "inputs": inputs}
    # A large batch or reply takes seconds to walk: never on the event loop.
    shape, values = await asyncio.to_thread(_check_inputs, request, input_shape)

    reply, vocab_size = await _forward(build_id, torchscript_key, request, deadline)

    if reply.get("non_finite") is True:
        raise _non_finite()
    if reply.get("too_large") is True:
        raise ApiError(
            "validation.failed", "The output is too large. Send a smaller batch.", 422
        )
    if "failed" in reply:
        if reply["failed"] == "forward":
            if input_shape is not None and shape[1:] != input_shape:
                raise ApiError(
                    "validation.failed",
                    f"Inputs of shape {shape} do not fit this model. Expected one sample "
                    f"of shape {input_shape}, or a batch of them.",
                    422,
                    {"expected_shape": input_shape, "dtype": dtype},
                )
            if dtype == "long":
                await asyncio.to_thread(_check_token_ids, values, vocab_size)
                # With several vocabularies an id can pass the check above (the
                # largest) and still be beyond its own table.
                if "index out of range in self" in str(reply.get("error")):
                    raise ApiError(
                        "validation.failed",
                        "A token id is beyond the vocabulary it is looked up in.",
                        422,
                    )
        # Good input: the failure is the model's, not the caller's.
        raise ModelFailed(str(reply.get("error"))[-2000:])
    return await asyncio.to_thread(_result, reply)
