"""Live progress within an epoch, and the limits on a run's time and log.

The trainers are the real generated scripts; where the executor is under test
a scripted trainer stands in for train.py and runs through the same process."""

import asyncio
import io
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from PIL import Image
from sqlalchemy import select

from studio_api.hpo import model_trial
from studio_api.models import RunMetric, RunStatus
from studio_api.training import executor
from studio_api.training.train_script import (
    _CHECKPOINTING,
    TRAIN_AUDIO,
    TRAIN_IMAGE,
    TRAIN_TABULAR,
    TRAIN_TEXT,
)
from test_jobs_abandoned import world  # noqa: F401 — fixture
from test_run_races import _trainer, harness  # noqa: F401 — `harness` is a fixture
from test_train_script_audio import two_pitch_clips
from test_train_script_controls import BASE_CONFIG, SIMPLE_MODEL, _write_workspace

PROGRESS = "studio_progress.json"
EPOCHS = 2

_IMAGE_MODEL = """
import torch.nn as nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 2))

    def forward(self, x):
        return self.net(x)
"""

_TEXT_MODEL = """
import torch.nn as nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(20, 4)
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(self.embedding(x).mean(dim=1))
"""

_AUDIO_MODEL = """
import torch.nn as nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(16, 2)

    def forward(self, x):
        return self.fc(x.mean(dim=(1, 3)))
"""


def every_batch(script: str) -> str:
    """The trainer, reporting after every batch rather than once a second."""
    assert script.count("PROGRESS_SECONDS = 1.0\n") == 1
    return script.replace("PROGRESS_SECONDS = 1.0\n", "PROGRESS_SECONDS = 0\n")


def _files(root: Path, files: dict[str, bytes]) -> None:
    for name, data in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)


def _png(shade: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (shade, 0, 0)).save(buffer, format="PNG")
    return buffer.getvalue()


def _image(root: Path) -> tuple[str, str, dict[str, Any]]:
    _files(root, {f"images/{name}/{i}.png": _png(shade + i)
                  for name, shade in (("a", 0), ("b", 200)) for i in range(8)})
    return TRAIN_IMAGE, _IMAGE_MODEL, {"input_shape": [3, 8, 8], "classes": ["a", "b"]}


def _audio(root: Path) -> tuple[str, str, dict[str, Any]]:
    _files(root, {f"audio/{name}": data for name, data in two_pitch_clips(8).items()})
    return TRAIN_AUDIO, _AUDIO_MODEL, {"input_shape": [1, 16, 21], "classes": ["high", "low"]}


def _text(root: Path) -> tuple[str, str, dict[str, Any]]:
    lines = [json.dumps({"text": word, "label": word}) for word in ("good", "bad")] * 8
    _files(root, {"data.jsonl": "\n".join(lines).encode()})
    return TRAIN_TEXT, _TEXT_MODEL, {"seq_len": 4, "vocab_size": 20}


def _tabular(root: Path) -> tuple[str, str, dict[str, Any]]:
    _write_workspace(root, SIMPLE_MODEL, {})
    return TRAIN_TABULAR, SIMPLE_MODEL, {"task": "classification", "label_column": "label"}


@pytest.mark.parametrize("data", [_tabular, _image, _text, _audio])
def test_every_trainer_reports_its_position_beside_the_epoch_metrics(
    data: Any, tmp_path: Path
) -> None:
    script, model, config = data(tmp_path)
    config |= {"entrypoint": "model:Net", "epochs": EPOCHS, "batch_size": 4}
    executor.write_workspace(tmp_path, {"model.py": model}, every_batch(script), config)

    done = subprocess.run(
        [sys.executable, "train.py"], cwd=tmp_path, capture_output=True, text=True, timeout=180,
        env={k: v for k, v in os.environ.items() if k != "STUDIO_METRICS_FILE"},
    )

    assert done.returncode == 0, done.stderr
    progress = json.loads((tmp_path / PROGRESS).read_text(encoding="utf-8"))
    assert progress["epoch"] == EPOCHS
    assert progress["step"] == progress["steps"] > 1
    assert progress["eta_seconds"] == 0
    assert progress["samples_per_second"] > 0
    assert math.isfinite(progress["loss"])
    assert ("gpu_utilization" in progress) <= torch.cuda.is_available()
    assert executor._progress_point((tmp_path / PROGRESS).read_bytes()) == progress
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    keys = [(row["split"], row["name"], row["step"]) for row in rows]
    assert len(keys) == len(set(keys))
    assert [step for split, name, step in keys if (split, name) == ("train", "loss")] == [1, 2]


def test_progress_is_written_at_most_once_an_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    trainer: dict[str, Any] = {"json": json, "math": math, "time": time, "torch": torch}
    exec(_CHECKPOINTING, trainer)

    def step(number: int, loss: float = 1.0) -> int | None:
        trainer["report_progress"](1, number, 10, loss, 1, time.time())
        path = tmp_path / PROGRESS
        return json.loads(path.read_text())["step"] if path.exists() else None

    assert step(1) is None  # an epoch shorter than the interval says nothing
    trainer["_reported"] -= 1.0
    assert step(2) == 2
    assert step(3) == 2
    trainer["_reported"] -= 1.0
    assert step(4, math.nan) == 4
    assert json.loads((tmp_path / PROGRESS).read_text())["loss"] is None


def _point(step: int) -> dict[str, Any]:
    return {"epoch": 1, "step": step, "steps": 9, "loss": None,
            "samples_per_second": 5.0, "eta_seconds": 2.0}


async def test_progress_is_published_while_training_and_never_stored(
    harness: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path  # noqa: F811
) -> None:
    run = await harness.world.run(RunStatus.queued)
    ctx = await harness.job(run)
    ended = tmp_path / "ended"
    seen: list[tuple[bool, dict[str, Any]]] = []
    real = executor.publish

    async def publish(channel: str, event: str, data: dict[str, Any]) -> None:
        if event == "run.progress":
            seen.append((ended.exists(), data))
        await real(channel, event, data)

    monkeypatch.setattr(executor, "publish", publish)
    writes = [
        json.dumps(_point(1) | {"extra": "dropped"}),
        "{half",
        "[" * 3000,
        json.dumps(_point(2) | {"eta_seconds": float("nan")}),
        "x" * 10_000,
        json.dumps(_point(2) | {"step": -1}),
        json.dumps(_point(2) | {"steps": 10**13}),
        json.dumps(_point(3)),
    ]
    _trainer(
        monkeypatch,
        f"import time\nfor text in {writes!r}:\n"
        f"    open({PROGRESS!r}, 'w').write(text); time.sleep(1.5)\n"
        f"open({str(ended)!r}, 'w').close()\n",
    )

    await asyncio.wait_for(executor.execute_training(ctx), 60)

    assert (await harness.read(run)).status == RunStatus.succeeded
    assert seen == [(False, {"run_id": str(run.id), **_point(step)}) for step in (1, 3)]
    stored = await harness.world.session.scalars(
        select(RunMetric).where(RunMetric.run_id == run.id)
    )
    assert stored.all() == []


async def test_a_hung_publish_does_not_hold_up_the_run(
    harness: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    run = await harness.world.run(RunStatus.queued)
    ctx = await harness.job(run)
    real = executor.publish
    hung: list[str] = []

    async def publish(channel: str, event: str, data: dict[str, Any]) -> None:
        if event == "run.progress":
            hung.append(event)
            await asyncio.sleep(3600)
        await real(channel, event, data)

    monkeypatch.setattr(executor, "publish", publish)
    _trainer(
        monkeypatch,
        f"import time\nopen({PROGRESS!r}, 'w').write({json.dumps(_point(1))!r}); time.sleep(2)\n",
    )

    await asyncio.wait_for(executor.execute_training(ctx), 30)

    assert hung
    assert (await harness.read(run)).status == RunStatus.succeeded


async def test_a_sweep_trial_runs_the_reporting_trainer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    _write_workspace(tmp_path, SIMPLE_MODEL, {})
    (tmp_path / "data.csv").rename(data / "data.csv")  # all a trial copies in
    setup = model_trial.TrialSetup(
        files={"model.py": SIMPLE_MODEL},
        script=every_batch(TRAIN_TABULAR),
        config=BASE_CONFIG | {"epochs": 2},
        data_dir=data,
        metric="val_loss",
    )
    reported: list[bool] = []
    real = model_trial._metric_lines

    def lines(workspace: Path) -> list[str]:
        reported.append((workspace / PROGRESS).exists())
        return real(workspace)

    async def not_cancelled() -> bool:
        return False

    monkeypatch.setattr(model_trial, "_metric_lines", lines)
    steps: list[int] = []
    trial = SimpleNamespace(
        report=lambda _value, step: steps.append(step), should_prune=lambda: False
    )

    value = await model_trial.run_trial(
        SimpleNamespace(is_cancelled=not_cancelled), trial, setup, {}  # type: ignore[arg-type]
    )

    assert reported[-1]  # it did write progress
    assert steps == [1, 2]
    assert math.isfinite(value)
