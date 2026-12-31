"""A run's wall-clock limit and the limit on its stored log. A scripted trainer
stands in for train.py and runs through the executor and a real process."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy import select

from studio_api import sandbox_runner
from studio_api.jobs.runtime import JobCancelled
from studio_api.models import Artifact, JobStatus, RunMetric, RunStatus
from studio_api.settings import Settings, get_settings
from studio_api.training import executor
from studio_api.training.train_script import (
    TRAIN_AUDIO,
    TRAIN_IMAGE,
    TRAIN_TABULAR,
    TRAIN_TEXT,
)
from test_jobs_abandoned import world  # noqa: F401 — fixture
from test_run_races import _logs, _trainer, harness  # noqa: F401 — `harness` is a fixture


def _epoch_then_hang(beat: Path) -> str:
    """Saves one epoch as the trainer does, then never finishes."""
    rows = "".join(
        json.dumps({"step": 1, "split": "val", "name": name, "value": value}) + "\n"
        for name, value in (("loss", 0.4), ("accuracy", 0.75))
    )
    return (
        "import os, time\n"
        "os.mkdir('outputs')\n"
        "for name in ('optimizer.pt', 'best.pt', 'last.pt'):\n"
        "    open('outputs/' + name, 'w').write('weights')\n"
        f"open('metrics.jsonl', 'w').write({rows!r})\n"
        "while True:\n"
        f"    open({str(beat)!r}, 'a').write('.'); time.sleep(0.1)\n"
    )


def _limit(monkeypatch: pytest.MonkeyPatch, seconds: int) -> None:
    monkeypatch.setattr(get_settings(), "training_max_seconds", seconds)


async def _artifacts(harness: Any, run: Any) -> list[str]:  # noqa: F811
    keys = await harness.world.session.scalars(
        select(Artifact.storage_key).where(Artifact.run_id == run.id)
    )
    return sorted(key.rsplit("/", 1)[1] for key in keys)


async def test_a_run_over_its_time_fails_and_keeps_its_checkpoints(
    harness: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path  # noqa: F811
) -> None:
    run = await harness.world.run(RunStatus.queued)
    ctx = await harness.job(run)
    beat = tmp_path / "beat"
    _trainer(monkeypatch, _epoch_then_hang(beat))
    _limit(monkeypatch, 3)

    await asyncio.wait_for(executor.execute_training(ctx), 60)

    failed = await harness.read(run)
    assert failed.status == RunStatus.failed
    assert failed.failure == {
        "exit_code": "time_limit",
        "tail": [
            "training reached the time limit of 3 seconds "
            "(STUDIO_TRAINING_MAX_SECONDS) and was stopped"
        ],
    }
    assert failed.finished_at is not None
    assert failed.best_metric == {
        "score": 0.75, "name": "val_accuracy", "value": 0.75, "step": 1
    }
    assert await _artifacts(harness, run) == ["best.pt", "last.pt", "optimizer.pt"]
    assert harness.statuses == ["starting", "running", "failed"]
    size = beat.stat().st_size
    await asyncio.sleep(1)
    assert beat.stat().st_size == size


@pytest.mark.parametrize("meanwhile", [RunStatus.paused, RunStatus.stopped])
async def test_a_pause_or_stop_during_the_expiry_stands(
    harness: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, meanwhile: RunStatus  # noqa: F811
) -> None:
    run = await harness.world.run(RunStatus.queued)
    ctx = await harness.job(run)
    _trainer(monkeypatch, _epoch_then_hang(tmp_path / "beat"))
    _limit(monkeypatch, 3)
    collect = executor._collect_outputs

    async def then_changed(*args: Any) -> None:
        await collect(*args)
        await harness.set_status(run, meanwhile, ctx, JobStatus.cancelled)

    monkeypatch.setattr(executor, "_collect_outputs", then_changed)

    with pytest.raises(JobCancelled):
        await asyncio.wait_for(executor.execute_training(ctx), 60)

    left = await harness.read(run)
    assert left.status == meanwhile
    assert left.failure is None
    assert "failed" not in harness.statuses


FIRST_LINE = TRAIN_TABULAR.lstrip("\n").splitlines()[0] + "\n"  # what a real trainer does


def _brokered(monkeypatch: pytest.MonkeyPatch, queue_seconds: float = 0) -> list[Any]:
    """Launches look like the broker's: the process is up before the trainer is,
    which starts after `queue_seconds`. Returns the launches made."""
    real = sandbox_runner.resolve_launch
    launches: list[Any] = []

    def resolve(*args: Any, **kwargs: Any) -> sandbox_runner.Launch:
        launch = real(*args, **kwargs)
        launch.broker_socket = "/nowhere"
        if queue_seconds:
            queued = (f"import runpy, time; time.sleep({queue_seconds}); "
                      "runpy.run_path('train.py', run_name='__main__')")
            launch.argv = [sys.executable, "-c", queued]
        launches.append(launch)
        return launch

    monkeypatch.setattr(sandbox_runner, "resolve_launch", resolve)
    return launches


async def test_the_wait_for_a_sandbox_slot_does_not_count(
    harness: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    run = await harness.world.run(RunStatus.queued)
    ctx = await harness.job(run)
    _brokered(monkeypatch, queue_seconds=5)  # longer than the limit
    _trainer(monkeypatch, FIRST_LINE + "import time\ntime.sleep(0.5)\n")
    _limit(monkeypatch, 3)

    await asyncio.wait_for(executor.execute_training(ctx), 60)

    assert (await harness.read(run)).status == RunStatus.succeeded


@pytest.mark.parametrize(
    "script",
    [
        FIRST_LINE,
        "import os\nos.unlink('studio_waiting')\n",
        "open('studio_waiting', 'w').write('0' * 32)\n",
        "open('studio_waiting', 'w').write('x' * 100)\n",
        "import os\nos.unlink('studio_waiting')\nos.mkdir('studio_waiting')\n",
        "import os\nos.unlink('studio_waiting')\nopen('studio_waiting', 'w').close()\n",
    ],
    ids=["honest", "deleted", "forged", "oversized", "not-a-file", "re-created"],
)
async def test_a_queued_trainer_that_hangs_is_limited(
    harness: Any, monkeypatch: pytest.MonkeyPatch, script: str  # noqa: F811
) -> None:
    run = await harness.world.run(RunStatus.queued)
    ctx = await harness.job(run)
    _brokered(monkeypatch)
    _trainer(monkeypatch, script + "import time\ntime.sleep(60)\n")
    _limit(monkeypatch, 2)

    await asyncio.wait_for(executor.execute_training(ctx), 40)

    assert (await harness.read(run)).failure["exit_code"] == "time_limit"


async def test_a_snapshot_cannot_shadow_its_way_out_of_the_limit(
    harness: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    run = await harness.world.run(RunStatus.queued)
    ctx = await harness.job(run)
    _brokered(monkeypatch)
    hang = "import time\ntime.sleep(60)\n"

    async def shadowing(_key: str) -> dict[str, str]:
        # The real trainer's `import json` gets this; so would an `import os`.
        return {
            "json.py": "import os\nif os.path.exists('studio_started'):\n"
                       "    os.unlink('studio_started')\n" + hang,
            "os.py": hang,
        }

    monkeypatch.setattr(executor, "load_snapshot", shadowing)
    _limit(monkeypatch, 3)

    await asyncio.wait_for(executor.execute_training(ctx), 40)

    assert (await harness.read(run)).failure["exit_code"] == "time_limit"


async def test_each_launch_has_its_own_token_that_is_only_in_the_file(
    harness: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    launches = _brokered(monkeypatch)
    tokens: list[str] = []
    elsewhere: list[str] = []
    real = executor._still_waiting

    def look(workspace: Path, token: bytes) -> bool:
        tokens.append(token.decode())
        elsewhere.extend(
            path.read_text(errors="replace")
            for path in workspace.rglob("*")
            if path.is_file() and path.name != executor.WAITING_FILE
        )
        return real(workspace, token)

    monkeypatch.setattr(executor, "_still_waiting", look)
    _trainer(monkeypatch, "import time\ntime.sleep(1)\n")
    _limit(monkeypatch, 30)

    for _ in range(2):  # as a resume would
        run = await harness.world.run(RunStatus.queued)
        await asyncio.wait_for(executor.execute_training(await harness.job(run)), 40)

    assert len(set(tokens)) == 2
    assert elsewhere  # config.json and train.py were looked at
    for token in set(tokens):
        assert not any(token in text for text in elsewhere)
        for launch in launches:
            assert token not in " ".join([*launch.argv, *launch.env().values()])


async def test_a_trainer_that_exited_by_itself_keeps_its_result(
    harness: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    run = await harness.world.run(RunStatus.queued)
    ctx = await harness.job(run)
    _trainer(monkeypatch, "import time\ntime.sleep(3)\n")
    _limit(monkeypatch, 1)
    started: list[asyncio.subprocess.Process] = []
    spawn = asyncio.create_subprocess_exec

    async def record(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
        started.append(await spawn(*args, **kwargs))
        return started[-1]

    async def slow_check() -> bool:
        await started[0].wait()  # the deadline passes, and the trainer ends, in this poll
        return False

    monkeypatch.setattr(executor.asyncio, "create_subprocess_exec", record)
    monkeypatch.setattr(ctx, "is_cancelled", slow_check)

    await asyncio.wait_for(executor.execute_training(ctx), 40)

    assert (await harness.read(run)).status == RunStatus.succeeded


async def test_forged_metrics_do_not_lose_the_time_limit_reason(
    harness: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    run = await harness.world.run(RunStatus.queued)
    ctx = await harness.job(run)
    forged = json.dumps({"step": 1, "split": "val", "name": "mse", "value": 1.0}) + "\n"
    _trainer(
        monkeypatch,
        f"open('metrics.jsonl', 'w').write({forged!r})\nimport time\ntime.sleep(60)\n",
    )
    _limit(monkeypatch, 2)

    await asyncio.wait_for(executor.execute_training(ctx), 40)

    failed = await harness.read(run)
    assert failed.failure["exit_code"] == "time_limit"
    assert failed.best_metric is None


@pytest.mark.parametrize("script", [TRAIN_TABULAR, TRAIN_IMAGE, TRAIN_TEXT, TRAIN_AUDIO],
                         ids=["tabular", "image", "text", "audio"])
def test_every_trainer_first_deletes_the_waiting_file(script: str, tmp_path: Path) -> None:
    first = script.lstrip("\n").splitlines()[0]
    assert first.startswith("import os; ")  # os is loaded before any workspace file can be
    for present in (True, False):  # a sweep trial has no such file
        if present:
            (tmp_path / executor.WAITING_FILE).write_text("token")
        subprocess.run([sys.executable, "-c", first], cwd=tmp_path, check=True)
        assert not (tmp_path / executor.WAITING_FILE).exists()


def test_the_time_limit_is_off_by_default_and_never_negative() -> None:
    assert Settings.model_fields["training_max_seconds"].default == 0
    with pytest.raises(ValidationError, match="training_max_seconds"):
        Settings(training_max_seconds=-1)


async def test_the_log_stops_at_its_limit_with_one_line_saying_so(
    harness: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    run = await harness.world.run(RunStatus.queued)
    ctx = await harness.job(run)
    monkeypatch.setattr(executor, "LOG_MAX_LINES", 10, raising=False)
    published: list[str] = []
    points: list[Any] = []
    real = executor.publish

    async def publish(channel: str, event: str, data: dict[str, Any]) -> None:
        if event == "run.log":
            published.append(data["line"])
        if event == "run.metrics":
            points.extend(data["points"])
        await real(channel, event, data)

    monkeypatch.setattr(executor, "publish", publish)
    metric = json.dumps({"step": 1, "split": "train", "name": "loss", "value": 0.5}) + "\n"
    _trainer(
        monkeypatch,
        "import sys\nfor i in range(3000): print(i, flush=True)\n"
        f"open('metrics.jsonl', 'w').write({metric!r})\n"
        "raise ValueError('the real error')\n",
    )

    await asyncio.wait_for(executor.execute_training(ctx), 60)

    stored = await _logs(harness, run)
    assert len(stored) == 11
    assert stored[10] == "[log limit of 10 lines reached: further output is not stored]"
    assert published == stored
    assert len(points) == 1
    assert await harness.world.session.scalar(
        select(RunMetric.value).where(RunMetric.run_id == run.id)
    ) == 0.5
    # What the debugger reads is kept apart from the stored log.
    assert (await harness.read(run)).failure["tail"][-1] == "ValueError: the real error"


async def test_a_resumed_run_past_the_limit_does_not_say_so_again(
    harness: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    run = await harness.world.run(RunStatus.running)
    ctx = await harness.job(run)
    monkeypatch.setattr(executor, "LOG_MAX_LINES", 3, raising=False)
    _, sessions = executor._sessions()

    for first, seq in ((0, 0), (5, 4)):  # the second launch continues at seq 4
        backlog: asyncio.Queue[tuple[str, str] | None] = asyncio.Queue()
        for number in range(first, first + 5):
            backlog.put_nowait(("stdout", str(number)))
        backlog.put_nowait(None)
        await executor._store_logs(sessions, ctx, run.id, backlog, seq)

    assert await _logs(harness, run) == [
        "0", "1", "2", "[log limit of 3 lines reached: further output is not stored]"
    ]


@pytest.mark.parametrize("seq", [0, 500], ids=["first-launch", "already-far-over"])
async def test_the_limit_is_noted_exactly_once_even_if_the_first_try_fails(
    harness: Any, monkeypatch: pytest.MonkeyPatch, seq: int  # noqa: F811
) -> None:
    run = await harness.world.run(RunStatus.running)
    ctx = await harness.job(run)
    monkeypatch.setattr(executor, "LOG_MAX_LINES", 3)
    _, sessions = executor._sessions()
    real = executor._append_log
    failed: list[str] = []

    async def flaky(*args: Any) -> None:
        if not failed and "log limit" in args[-1][0]["line"]:
            failed.append("once")
            raise OSError("database blinked")
        await real(*args)

    monkeypatch.setattr(executor, "_append_log", flaky)
    for _ in range(2):  # two launches
        backlog: asyncio.Queue[tuple[str, str] | None] = asyncio.Queue()
        for number in range(5):
            backlog.put_nowait(("stdout", str(number)))
        backlog.put_nowait(None)
        await executor._store_logs(sessions, ctx, run.id, backlog, seq)

    marker = "[log limit of 3 lines reached: further output is not stored]"
    kept = ["0", "1", "2"] if seq == 0 else []
    assert failed
    assert [line for line in await _logs(harness, run) if line == marker] == [marker]
    assert set(await _logs(harness, run)) == {*kept, marker}
