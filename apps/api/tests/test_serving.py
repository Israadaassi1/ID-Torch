"""Endpoint models run in sandbox processes (`deploy/inference.py` and
`serve_script.py`): the answers, and what a hostile or broken process can do.

Real processes throughout. `serve_model` gives them a real TorchScript artifact;
`serve_script` replaces the server script with one that misbehaves."""

import asyncio
import io
import json
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import torch
from botocore.exceptions import ReadTimeoutError

from studio_api import sandbox_runner
from studio_api.deploy import inference
from studio_api.deploy.serve_script import SERVE_SCRIPT
from studio_api.errors import ApiError
from studio_api.settings import get_settings
from studio_api.storage import service as storage


def stop_model_servers() -> None:
    """Model processes and their cache outlive a test's event loop."""
    for server in list(inference._servers):
        inference._close(server)
    inference._cache.clear()
    inference._loading.clear()
    inference._waiters.clear()


@pytest.fixture(autouse=True)
def no_model_servers() -> Iterator[None]:
    stop_model_servers()
    yield
    stop_model_servers()


def scripted(module: torch.nn.Module) -> bytes:
    buffer = io.BytesIO()
    torch.jit.save(torch.jit.script(module), buffer)  # type: ignore[no-untyped-call]
    return buffer.getvalue()


def serve_model(monkeypatch: pytest.MonkeyPatch, module: torch.nn.Module) -> list[str]:
    """Make every build's artifact this module. Returns the keys downloaded."""
    data = scripted(module)
    downloads: list[str] = []

    def download(key: str, dest: Path, _deadline: float) -> None:
        downloads.append(key)
        dest.write_bytes(data)

    monkeypatch.setattr(inference, "_download", download)
    return downloads


def serve_script(monkeypatch: pytest.MonkeyPatch, body: str, ready: str = "") -> None:
    """A server that says it is ready, then runs `body` for each request (`rid`
    is its id, `request` the whole of it)."""
    script = (
        "import json, os, sys, time\n"
        "def send(reply):\n"
        "    sys.stdout.write(json.dumps(reply) + '\\n')\n"
        "    sys.stdout.flush()\n"
        f"{ready or 'send({\"ready\": True, \"vocab_size\": None})'}\n"
        "for line in sys.stdin:\n"
        "    request = json.loads(line)\n"
        "    rid = request['id']\n"
        + "".join(f"    {row}\n" for row in body.splitlines())
    )
    monkeypatch.setattr(inference, "SERVE_SCRIPT", script)
    monkeypatch.setattr(inference, "_download", lambda _key, dest, _by: dest.write_bytes(b""))


GOOD = "send({'id': rid, 'output': [[1.0]], 'argmax': [0], 'probabilities': [[1.0]]})"
GOOD_RESULT = {"output": [[1.0]], "argmax": [0], "probabilities": [[1.0]]}


def limit(monkeypatch: pytest.MonkeyPatch, **values: int | float) -> None:
    for name, value in values.items():
        monkeypatch.setattr(get_settings(), name, value)


def only_server() -> Any:
    (server,) = inference._servers
    return server


async def predict(build_id: uuid.UUID, inputs: Any = None, **kwargs: Any) -> dict[str, Any]:
    inputs = [1.0, 2.0] if inputs is None else inputs
    return await inference.predict(build_id, "k", inputs, **kwargs)


async def until(condition: Callable[[], object]) -> None:
    async with asyncio.timeout(15):
        while not condition():  # noqa: ASYNC110 - no event to wait for
            await asyncio.sleep(0.05)


class Double(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 2


class Loops(torch.nn.Module):
    """Never returns for an input that starts with a negative number."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        while bool(x[0, 0] < 0):
            pass
        return x


def in_process(module: torch.nn.Module, inputs: Any, dtype: str) -> dict[str, Any]:
    """What the API answered when it ran models itself."""
    kind = torch.long if dtype == "long" else torch.float32
    tensor = torch.tensor(inputs, dtype=torch.float64 if kind == torch.long else kind).to(kind)
    if tensor.dim() == 1:
        tensor = tensor.unsqueeze(0)
    with torch.no_grad():
        output = module(tensor)
    probs = torch.softmax(output, dim=-1) if output.dim() >= 2 else output
    return {
        "output": output.tolist(),
        "argmax": torch.argmax(output, dim=-1).tolist() if output.dim() >= 2 else None,
        "probabilities": probs.tolist(),
    }


class Flat(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.sum(dim=1)


@pytest.mark.parametrize(
    ("module", "inputs", "dtype"),
    [
        (torch.nn.Linear(3, 4), [0.1, 1e-30, -7.3], "float32"),
        (torch.nn.Linear(3, 4), [[0.1, 16777217.0, 3.4e38], [1, 2, 3]], "float32"),
        (torch.nn.Embedding(50, 3), [[0, 49], [1.9, 2]], "long"),
        (Flat(), [[0.1, 0.2], [0.3, 0.4]], "float32"),
    ],
)
async def test_the_answers_are_those_of_running_the_model_here(
    monkeypatch: pytest.MonkeyPatch, module: torch.nn.Module, inputs: Any, dtype: str
) -> None:
    serve_model(monkeypatch, module.eval())
    expected = in_process(module, inputs, dtype)
    if "inf" in json.dumps(expected["output"]).lower() or "NaN" in json.dumps(expected["output"]):
        with pytest.raises(ApiError) as raised:
            await predict(uuid.uuid4(), inputs, dtype=dtype)
        assert raised.value.code == "model.non_finite_output"
    else:
        assert await predict(uuid.uuid4(), inputs, dtype=dtype) == expected


def test_the_api_does_not_import_torch_to_serve() -> None:
    code = "import sys, studio_api.deploy.inference; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], timeout=120).returncode == 0


_NOISY_TORCH = """
import os

class jit:
    @staticmethod
    def load(path, map_location):
        os.write(1, b"native noise\\n")
        print("python noise", flush=True)
        class Module:
            def eval(self): pass
            def modules(self): return []
        return Module()
"""


def test_nothing_the_model_writes_to_stdout_reaches_the_replies(tmp_path: Path) -> None:
    (tmp_path / "torch.py").write_text(_NOISY_TORCH, encoding="utf-8")  # found first
    (tmp_path / "serve.py").write_text(SERVE_SCRIPT, encoding="utf-8")
    with subprocess.Popen(
        [sys.executable, "serve.py", "60", "60", "1000000"],
        cwd=tmp_path, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ) as process:
        assert process.stdout is not None
        first = process.stdout.readline()  # sent once the noisy load is over
        rest, noise = process.communicate(timeout=60)  # closes stdin: it ends
    assert json.loads(first)["ready"] is True
    assert b"native noise" in noise and b"python noise" in noise, noise
    assert rest == b""


async def test_bad_shapes_and_token_ids_are_the_callers_fault(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve_model(monkeypatch, torch.nn.Embedding(5, 2))
    with pytest.raises(ApiError) as raised:
        await predict(uuid.uuid4(), [1, 5], dtype="long", input_shape=[2])
    assert raised.value.message == "Token ids must be between 0 and 4."


async def test_inputs_too_large_to_send_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inference, "MAX_REQUEST_BYTES", 100)
    with pytest.raises(ApiError) as raised:
        await predict(uuid.uuid4(), [1.0] * 100)
    assert (raised.value.status, raised.value.message) == (422, "Inputs are too large.")
    assert not inference._servers


_REPLY = "{'id': rid, 'output': %s, 'argmax': None, 'probabilities': %s}"

# Body of the request loop -> a word of the logged reason.
_HOSTILE = {
    "not json": ("print('hello', flush=True)", "something else"),
    "not an object": ("send([1])", "not an object"),
    "not utf-8": ("os.write(1, b'\\xff\\xfe\\n')", "something else"),
    "another request's id": (GOOD.replace("rid", "'0' * 32"), "not to this request"),
    "no id": ("send({'output': []})", "not to this request"),
    "missing fields": ("send({'id': rid, 'output': [1.0]})", "wrong fields"),
    "extra fields": (GOOD[:-2] + ", 'html': 'x'})", "wrong fields"),
    "not numbers": (f"send({_REPLY % ('[\"a\"]', '[\"a\"]')})", "not numbers"),
    "ragged": (f"send({_REPLY % ('[[1.0], []]', '[[1.0], []]')})", "not rectangular"),
    "shapes differ": (f"send({_REPLY % ('[1.0]', '[1.0, 2.0]')})", "do not fit"),
    "too deep": (
        "d = '[' * 30 + ']' * 30\n"
        "print('{\"id\": \"%s\", \"output\": %s, \"argmax\": null, "
        "\"probabilities\": []}' % (rid, d), flush=True)",
        "nested too deeply",
    ),
    "deeper than the parser": ("print('[' * 100000, flush=True)", "something else"),
    "half a line": ("os.write(1, b'{\"id\"')\nos._exit(0)", "exited with 0"),
    "huge integer": (f"send({_REPLY % ('[10 ** 30]', '[1.0]')})", "not numbers"),
    "exits": ("os._exit(3)", "exited with 3"),
    "closes its output": ("os.close(1)\ntime.sleep(60)", "closed its output"),
    "invented failure": ("send({'id': rid, 'failed': 'forward', 'error': 'no'})", "no"),
}
# A reply to the right request, in order, with a bad result: nothing to resync.
_PROCESS_KEPT = {
    "missing fields", "extra fields", "not numbers", "ragged", "shapes differ",
    "too deep", "invented failure", "huge integer",
}


# Windows: the venv's launcher holds the pipe too, so there it only times out.
_NEEDS_POSIX = pytest.mark.skipif(sys.platform == "win32", reason="no end of file")


@pytest.mark.parametrize(
    "name",
    [pytest.param(n, marks=_NEEDS_POSIX) if n == "closes its output" else n for n in _HOSTILE],
)
async def test_a_hostile_reply_is_a_plain_failure_and_the_next_request_starts_again(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    body, reason = _HOSTILE[name]
    serve_script(monkeypatch, body)
    build_id = uuid.uuid4()
    with pytest.raises(inference.ModelFailed, match=reason):
        await predict(build_id)
    serve_script(monkeypatch, GOOD)
    if name not in _PROCESS_KEPT:
        assert not inference._cache
        assert await predict(build_id) == GOOD_RESULT


async def test_requests_and_replies_are_checked_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ran_on: dict[str, int] = {}

    def noting(name: str) -> None:
        function = getattr(inference, name)

        def noted(*args: Any) -> Any:
            ran_on[name] = threading.get_ident()
            return function(*args)

        monkeypatch.setattr(inference, name, noted)

    for name in ("_sample_shape", "_result", "_check_token_ids"):
        noting(name)
    serve_model(monkeypatch, torch.nn.Embedding(5, 2))
    build_id = uuid.uuid4()
    await predict(build_id, [1, 2], dtype="long")
    with pytest.raises(ApiError):
        await predict(build_id, [1, 5], dtype="long")
    assert set(ran_on) == {"_sample_shape", "_result", "_check_token_ids"}
    assert threading.get_ident() not in ran_on.values()


async def test_non_finite_numbers_in_a_reply_are_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    serve_script(monkeypatch, f"send({_REPLY % ('[float(\"nan\")]', '[1.0]')})")
    with pytest.raises(ApiError) as raised:
        await predict(uuid.uuid4())
    assert raised.value.code == "model.non_finite_output"


async def test_an_oversized_reply_is_not_read_to_the_end(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inference, "MAX_REPLY_BYTES", 1000)
    serve_script(monkeypatch, "while True:\n    os.write(1, b'x' * 65536)")
    with pytest.raises(inference.ModelFailed, match="too large"):
        await predict(uuid.uuid4())


async def test_output_nobody_asked_for_is_never_the_next_callers_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve_script(monkeypatch, GOOD + "\nsys.stdout.write('{}\\n')\nsys.stdout.flush()")
    build_id = uuid.uuid4()
    assert await predict(build_id) == GOOD_RESULT
    first = only_server()
    await asyncio.sleep(0.3)
    assert await predict(build_id) == GOOD_RESULT
    assert inference._cache[build_id] is not first


async def test_a_flood_of_stderr_does_not_block_or_pile_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve_script(monkeypatch, "sys.stderr.write('x' * 10_000_000)\n" + GOOD)
    assert await predict(uuid.uuid4()) == GOOD_RESULT
    assert len(only_server()._stderr) <= inference._STDERR_KEPT


@pytest.mark.parametrize(
    ("body", "inputs"),
    [
        ("time.sleep(60)", [1.0]),
        # Never reads again, so the API's write is what would block.
        ("pass", [1.0] * 500_000),
    ],
    ids=["no reply", "stops reading"],
)
async def test_the_time_limit_kills_the_process(
    monkeypatch: pytest.MonkeyPatch, body: str, inputs: list[float]
) -> None:
    ready = "send({'ready': True})\ntime.sleep(60)" if body == "pass" else ""
    serve_script(monkeypatch, body, ready)
    limit(monkeypatch, serving_timeout_seconds=1)
    started = time.monotonic()
    with pytest.raises(ApiError) as raised:
        await predict(uuid.uuid4(), inputs)
    assert (raised.value.status, raised.value.code) == (500, "sandbox.timeout")
    assert time.monotonic() - started < 30
    assert not inference._cache


async def test_a_looping_model_times_out_and_the_next_request_is_served(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve_model(monkeypatch, Loops())
    limit(monkeypatch, serving_timeout_seconds=3)
    build_id = uuid.uuid4()
    with pytest.raises(ApiError) as raised:
        await predict(build_id, [-1.0])
    assert raised.value.code == "sandbox.timeout"
    assert (await predict(build_id, [1.0]))["output"] == [[1.0]]


@pytest.mark.parametrize("end", ["closed stdin", "time limit"])
def test_a_looping_model_ends_without_the_api(tmp_path: Path, end: str) -> None:
    """The API was killed: stdin closes. If even that went unseen, the process
    has its own limit."""
    (tmp_path / "model.ts").write_bytes(scripted(Loops()))
    (tmp_path / "serve.py").write_text(SERVE_SCRIPT, encoding="utf-8")
    predict_limit = "60" if end == "closed stdin" else "2"
    with subprocess.Popen(
        [sys.executable, "serve.py", "60", predict_limit, "1000000"],
        cwd=tmp_path, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    ) as process:
        assert process.stdin is not None and process.stdout is not None
        assert json.loads(process.stdout.readline())["ready"] is True
        process.stdin.write(b'{"id": "1", "dtype": "float32", "inputs": [-1.0]}\n')
        process.stdin.flush()
        time.sleep(0.5)
        assert process.poll() is None
        if end == "closed stdin":
            process.stdin.close()
        try:
            process.wait(30)
        finally:
            process.kill()


async def test_a_crashed_process_is_replaced(monkeypatch: pytest.MonkeyPatch) -> None:
    downloads = serve_model(monkeypatch, Double())
    build_id = uuid.uuid4()
    first = await predict(build_id)
    server = only_server()
    server._process.kill()
    server._process.wait(10)
    assert await predict(build_id) == first
    assert inference._cache[build_id] is not server
    assert len(downloads) == 2


@pytest.mark.parametrize(
    "ready",
    ["print('nope', flush=True)", "send({'ready': True, 'vocab_size': 'x'})", "sys.exit(1)"],
)
async def test_a_bad_start_is_not_cached(monkeypatch: pytest.MonkeyPatch, ready: str) -> None:
    serve_script(monkeypatch, GOOD, ready)
    build_id = uuid.uuid4()
    with pytest.raises(inference.ModelFailed):
        await predict(build_id)
    assert not inference._cache and not inference._servers
    serve_script(monkeypatch, GOOD)
    assert await predict(build_id) == GOOD_RESULT


async def test_a_start_that_takes_too_long_is_a_503(monkeypatch: pytest.MonkeyPatch) -> None:
    serve_script(monkeypatch, GOOD, "time.sleep(60)")
    limit(monkeypatch, serving_start_timeout_seconds=1)
    with pytest.raises(ApiError) as raised:
        await predict(uuid.uuid4())
    assert (raised.value.status, raised.value.code) == (503, "sandbox.unavailable")
    assert not inference._servers


async def test_no_sandbox_is_a_503_that_does_not_say_why(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise sandbox_runner.SandboxUnavailable("no socket at /run/secret")

    serve_script(monkeypatch, GOOD)
    monkeypatch.setattr(sandbox_runner, "resolve_launch", refuse)
    with pytest.raises(ApiError) as raised:
        await predict(uuid.uuid4())
    assert (raised.value.status, raised.value.code) == (503, "sandbox.unavailable")
    assert "secret" not in raised.value.message


async def test_a_refusal_by_the_broker_is_a_503(monkeypatch: pytest.MonkeyPatch) -> None:
    serve_script(monkeypatch, GOOD, "sys.exit(125)")
    monkeypatch.setattr(sandbox_runner, "launch_failure", lambda *_args: "at capacity")
    with pytest.raises(ApiError) as raised:
        await predict(uuid.uuid4())
    assert raised.value.code == "sandbox.unavailable"


async def test_an_idle_process_is_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    serve_script(monkeypatch, GOOD)
    limit(monkeypatch, serving_idle_seconds=0.3)
    await predict(uuid.uuid4())
    server = only_server()
    directory = Path(server._launch.cwd)
    await until(lambda: not inference._servers)
    assert not inference._cache
    assert server._process.poll() is not None
    assert not directory.exists()  # noqa: ASYNC240


async def test_eviction_waits_for_the_prediction_in_flight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve_script(monkeypatch, "time.sleep(1)\n" + GOOD)
    limit(monkeypatch, serving_max_models=1)
    first = asyncio.create_task(predict(uuid.uuid4()))
    await until(lambda: inference._cache)
    second = uuid.uuid4()
    assert await asyncio.gather(first, predict(second)) == [GOOD_RESULT, GOOD_RESULT]
    assert list(inference._cache) == [second]


async def test_a_full_cache_of_busy_models_is_a_503(monkeypatch: pytest.MonkeyPatch) -> None:
    serve_script(monkeypatch, "time.sleep(4)\n" + GOOD)
    limit(monkeypatch, serving_max_models=1, serving_start_timeout_seconds=2)
    first = asyncio.create_task(predict(uuid.uuid4()))
    await until(lambda: inference._cache)
    results = await asyncio.gather(
        predict(uuid.uuid4()), predict(uuid.uuid4()), return_exceptions=True
    )
    assert [getattr(r, "code", r) for r in results] == ["sandbox.unavailable"] * 2
    assert await first == GOOD_RESULT


async def test_a_burst_of_cold_builds_stays_under_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve_script(monkeypatch, GOOD)
    limit(monkeypatch, serving_max_models=2)
    spawning = most_spawning = most_alive = 0
    spawn = inference._Server._spawn
    counted = threading.Lock()

    def counting(server: Any, *args: Any) -> None:
        nonlocal spawning, most_spawning, most_alive
        with counted:
            spawning += 1
            most_spawning = max(most_spawning, spawning)
            others = sum(s.alive for s in list(inference._servers) if s is not server)
            most_alive = max(most_alive, others + 1)
        time.sleep(0.3)  # long enough for every start that is allowed to overlap
        try:
            spawn(server, *args)
        finally:
            with counted:
                spawning -= 1

    monkeypatch.setattr(inference._Server, "_spawn", counting)
    results = await asyncio.gather(*(predict(uuid.uuid4()) for _ in range(6)))
    assert results == [GOOD_RESULT] * 6
    assert most_spawning == 2
    assert most_alive <= 2


async def test_builds_that_are_always_busy_do_not_keep_another_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve_script(monkeypatch, "time.sleep(0.3)\n" + GOOD)
    limit(monkeypatch, serving_max_models=2)
    stop = False

    async def hammer(build_id: uuid.UUID) -> int:
        served = 0
        while not stop:
            assert await predict(build_id) == GOOD_RESULT  # none refused or cut off
            served += 1
        return served

    hogs = [uuid.uuid4(), uuid.uuid4()]
    hammering = [asyncio.create_task(hammer(b)) for b in hogs for _ in range(3)]
    try:
        await until(lambda: len(inference._cache) == 2)
        for _ in range(2):
            async with asyncio.timeout(20):
                assert await predict(uuid.uuid4()) == GOOD_RESULT
    finally:
        stop = True
        served = await asyncio.gather(*hammering)
    assert all(served)
    assert len(inference._servers) <= 2


async def test_a_deep_queue_does_not_keep_the_slot_it_waits_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Four slow builds with many requests each: a fifth waits for one forward
    pass and a start, not for a queue to drain, and no queued request is lost."""
    serve_script(
        monkeypatch,
        "time.sleep(1.5)\n"
        "value = [[float(request['inputs'][0])]]\n"
        "send({'id': rid, 'output': value, 'argmax': [0], 'probabilities': value})",
    )
    limit(monkeypatch, serving_max_models=4)
    builds = [uuid.uuid4() for _ in range(4)]
    for build_id in builds:
        await predict(build_id, [0.0])
    queued = [
        asyncio.create_task(predict(build_id, [float(n)]))
        for n in range(1, 11)  # 15 seconds of work for each
        for build_id in builds
    ]
    await asyncio.sleep(0.3)
    started = time.monotonic()
    assert (await predict(uuid.uuid4(), [99.0]))["output"] == [[99.0]]
    assert time.monotonic() - started < 8  # its own pass is 1.5 of that
    answers = await asyncio.gather(*queued)
    assert [a["output"][0][0] for a in answers] == [float(n) for n in range(1, 11) for _ in builds]


async def test_slots_go_to_the_builds_in_the_order_they_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve_script(monkeypatch, "time.sleep(0.5)\n" + GOOD)
    limit(monkeypatch, serving_max_models=1)
    keys: list[str] = []
    monkeypatch.setattr(
        inference, "_download", lambda key, dest, _by: (keys.append(key), dest.write_bytes(b""))
    )
    asked = []
    for key in "abcd":
        asked.append(asyncio.create_task(inference.predict(uuid.uuid4(), key, [1.0])))
        await asyncio.sleep(0.01)
    assert await asyncio.gather(*asked) == [GOOD_RESULT] * 4
    assert keys == list("abcd")


async def test_the_deadline_covers_the_wait_and_leaves_the_process_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve_script(monkeypatch, "time.sleep(float(request['inputs'][0]))\n" + GOOD)
    build_id = uuid.uuid4()
    await predict(build_id, [0.0])
    server = only_server()
    limit(monkeypatch, serving_deadline_seconds=3, serving_timeout_seconds=20)
    started = time.monotonic()
    results = await asyncio.gather(
        *(predict(build_id, [2.0]) for _ in range(3)), return_exceptions=True
    )
    assert time.monotonic() - started < 5
    # One is answered, one is cut off mid-pass, one is never sent. Which is which
    # varies: inputs are checked in threads before the requests queue.
    assert GOOD_RESULT in results
    assert sorted(getattr(r, "code", "answered") for r in results) == [
        "answered", "sandbox.timeout", "sandbox.unavailable",
    ]
    assert await predict(build_id, [0.0]) == GOOD_RESULT
    assert only_server() is server


async def test_the_deadline_covers_a_start(monkeypatch: pytest.MonkeyPatch) -> None:
    serve_script(monkeypatch, GOOD, "time.sleep(60)")
    limit(monkeypatch, serving_deadline_seconds=2)
    started = time.monotonic()
    with pytest.raises(ApiError) as raised:
        await predict(uuid.uuid4())
    assert raised.value.code == "sandbox.unavailable"
    assert time.monotonic() - started < 6


class _Body:
    def __init__(self, chunks: Iterator[bytes]) -> None:
        self.chunks = chunks

    def iter_chunks(self, _size: int) -> Iterator[bytes]:
        return self.chunks

    def close(self) -> None:
        pass


def _storage_answering(monkeypatch: pytest.MonkeyPatch, get_object: Callable[..., Any]) -> None:
    client = SimpleNamespace(get_object=get_object)
    monkeypatch.setattr(storage, "bounded_s3", lambda: client)


async def test_a_trickling_download_ends_at_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def trickle() -> Iterator[bytes]:
        for _ in range(600):
            time.sleep(0.1)
            yield b"x"

    _storage_answering(monkeypatch, lambda **_kwargs: {"Body": _Body(trickle())})
    limit(monkeypatch, serving_start_timeout_seconds=1)
    started = time.monotonic()
    with pytest.raises(ApiError) as raised:
        await predict(uuid.uuid4())
    assert (raised.value.status, raised.value.code) == (503, "sandbox.unavailable")
    await until(lambda: not inference._servers)  # the download itself gave up
    assert time.monotonic() - started < 10


async def test_storage_that_does_not_answer_is_a_503(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(**_kwargs: Any) -> Any:
        raise ReadTimeoutError(endpoint_url="http://storage.internal")

    _storage_answering(monkeypatch, fail)
    with pytest.raises(ApiError) as raised:
        await predict(uuid.uuid4())
    assert (raised.value.status, raised.value.code) == (503, "sandbox.unavailable")


def test_only_the_serving_client_has_short_timeouts() -> None:
    bounded, usual = storage.bounded_s3().meta.config, storage.s3().meta.config
    assert (bounded.connect_timeout, bounded.read_timeout) == (3, 5)
    assert (usual.connect_timeout, usual.read_timeout) == (60, 60)


@pytest.mark.parametrize(
    ("inputs", "why"),
    [
        ([[1.0]] * 200, "more values than fit"),
        ([[1.2345678901234567e-30]] * 100, "more bytes than fit"),
    ],
    ids=["values", "bytes"],
)
async def test_an_output_too_large_is_a_422_and_the_process_stays(
    monkeypatch: pytest.MonkeyPatch, inputs: list[list[float]], why: str
) -> None:
    monkeypatch.setattr(inference, "MAX_REPLY_BYTES", 1500)  # 187 values at the most
    serve_model(monkeypatch, Double())
    build_id = uuid.uuid4()
    await predict(build_id)
    server = only_server()
    with pytest.raises(ApiError) as raised:
        await predict(build_id, inputs)
    assert (raised.value.status, raised.value.code) == (422, "validation.failed"), why
    assert raised.value.message == "The output is too large. Send a smaller batch."
    assert (await predict(build_id))["output"] == [[2.0, 4.0]]
    assert only_server() is server


async def test_a_timer_that_fires_a_little_early_is_still_a_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows timers can: the write that the kill breaks must not read as a
    crash."""
    real = threading.Timer
    serve_script(monkeypatch, GOOD, "send({'ready': True})\ntime.sleep(60)")  # never reads
    limit(monkeypatch, serving_timeout_seconds=4)
    monkeypatch.setattr(
        inference.threading, "Timer", lambda seconds, function: real(seconds / 4, function)
    )
    with pytest.raises(ApiError) as raised:
        await predict(uuid.uuid4(), [1.0] * 500_000)
    assert raised.value.code == "sandbox.timeout"


async def test_a_caller_that_goes_away_does_not_cancel_the_load_for_others(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve_script(monkeypatch, GOOD, "time.sleep(1)\nsend({'ready': True})")
    build_id = uuid.uuid4()
    gone = asyncio.create_task(predict(build_id))
    stays = asyncio.create_task(predict(build_id))
    await asyncio.sleep(0.3)
    gone.cancel()
    assert await stays == GOOD_RESULT
    with pytest.raises(asyncio.CancelledError):
        await gone


async def test_a_process_is_never_asked_twice_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Also not when the caller of the exchange in flight goes away."""
    serve_script(monkeypatch, "time.sleep(0.5)\n" + GOOD)
    asking = most = 0
    exchange = inference._Server.exchange

    def counting(server: Any, *args: Any) -> Any:
        nonlocal asking, most
        asking += 1
        most = max(most, asking)
        try:
            return exchange(server, *args)
        finally:
            asking -= 1

    monkeypatch.setattr(inference._Server, "exchange", counting)
    build_id = uuid.uuid4()
    await predict(build_id)
    gone = asyncio.create_task(predict(build_id))
    await until(lambda: asking)
    gone.cancel()
    assert await predict(build_id) == GOOD_RESULT
    assert most == 1


async def test_shutdown_with_a_load_still_waiting_for_room(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve_script(monkeypatch, "time.sleep(2)\n" + GOOD)
    limit(monkeypatch, serving_max_models=1)
    first = asyncio.create_task(predict(uuid.uuid4()))
    await until(lambda: inference._cache)
    second = asyncio.create_task(predict(uuid.uuid4()))
    await until(lambda: inference._waiters)
    await asyncio.wait_for(inference.close_all(), 30)
    results = await asyncio.wait_for(
        asyncio.gather(first, second, return_exceptions=True), 30
    )
    assert getattr(results[1], "code", results[1]) == "sandbox.unavailable"
    assert not inference._servers and not inference._cache and not inference._waiters


async def test_a_caller_that_goes_away_does_not_hand_its_reply_to_the_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve_script(
        monkeypatch,
        "time.sleep(0.5)\n"
        "value = [[float(request['inputs'][0])]]\n"
        "send({'id': rid, 'output': value, 'argmax': [0], 'probabilities': value})",
    )
    build_id = uuid.uuid4()
    await predict(build_id, [1.0])
    gone = asyncio.create_task(predict(build_id, [2.0]))
    await asyncio.sleep(0.1)
    gone.cancel()
    assert (await predict(build_id, [3.0]))["output"] == [[3.0]]
    with pytest.raises(asyncio.CancelledError):
        await gone
    assert only_server().users == 0


async def test_shutdown_leaves_nothing_behind(monkeypatch: pytest.MonkeyPatch) -> None:
    serve_script(monkeypatch, "if request['inputs'][0] < 0:\n    time.sleep(60)\n" + GOOD)
    await predict(uuid.uuid4())
    busy = asyncio.create_task(predict(uuid.uuid4(), [-1.0]))
    await asyncio.sleep(1)
    loading = asyncio.create_task(predict(uuid.uuid4()))
    await asyncio.sleep(0)
    servers = list(inference._servers)
    directories = [Path(s._launch.cwd) for s in servers if s._launch]
    await asyncio.wait_for(inference.close_all(), 30)
    await asyncio.wait_for(asyncio.gather(busy, loading, return_exceptions=True), 30)
    await inference.close_all()
    assert not inference._servers and not inference._cache
    assert all(s._process is None or s._process.poll() is not None for s in servers)
    assert not any(directory.exists() for directory in directories)


async def test_the_time_a_process_takes_to_start_is_told_apart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve_script(monkeypatch, GOOD, "time.sleep(1)\nsend({'ready': True})")
    build_id = uuid.uuid4()
    await predict(build_id)
    assert inference.start_wait_seconds.get() >= 1
    await predict(build_id)
    assert inference.start_wait_seconds.get() < 0.5


async def test_the_endpoint_answers_503_without_a_sandbox(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_deploy import _deployed

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise sandbox_runner.SandboxUnavailable("broker is down")

    async with client:
        user, _pid, _version, deployment = await _deployed(client, "nosandbox")
        key = (await client.post(
            f"/api/v1/deployments/{deployment['id']}/keys",
            json={"name": "k"}, headers=user["headers"],
        )).json()["key"]
        monkeypatch.setattr(sandbox_runner, "resolve_launch", refuse)
        r = await client.post(
            f"/api/v1/endpoints/{deployment['slug']}/predict",
            json={"inputs": [0.0, 0.0]}, headers={"x-endpoint-key": key},
        )
        assert r.status_code == 503, r.text
        assert r.json()["error"]["code"] == "sandbox.unavailable"
