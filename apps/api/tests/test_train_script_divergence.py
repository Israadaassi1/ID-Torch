"""Trainer divergence detection (FR-7.4, R2.2). Runs the real generated
trainer script as a subprocess against synthetic data and real torch — no
DB, no Celery, no mocking of the numerics. Verifies both that genuine
divergence is caught (and lands in stderr for the debugger's rule-based
classifier to recognize) and that ordinary, well-behaved training is left
alone (no false positives)."""

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from studio_api.training.debugger import classify_error
from studio_api.training.train_script import TRAIN_TABULAR, TRAIN_TEXT

FEATURE_COLUMNS = ["f0", "f1", "f2", "f3"]
N_ROWS = 40


def _write_workspace(tmp_path: Path, model_source: str, config: dict[str, object]) -> Path:
    (tmp_path / "train.py").write_text(TRAIN_TABULAR, encoding="utf-8")
    (tmp_path / "model.py").write_text(model_source, encoding="utf-8")
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")

    lines = [",".join([*FEATURE_COLUMNS, "label"])]
    for i in range(N_ROWS):
        values = [str((i * 7 + j * 3) % 11 / 10) for j in range(len(FEATURE_COLUMNS))]
        lines.append(",".join([*values, str(i % 2)]))
    (tmp_path / "data.csv").write_text("\n".join(lines), encoding="utf-8")
    return tmp_path


def _run(tmp_path: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["STUDIO_METRICS_FILE"] = str(tmp_path / "metrics.jsonl")
    return subprocess.run(
        [sys.executable, "train.py"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _metrics(tmp_path: Path) -> list[dict[str, object]]:
    path = tmp_path / "metrics.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


BASE_CONFIG = {
    "entrypoint": "model:Net",
    "task": "classification",
    "label_column": "label",
    "batch_size": 8,
    "val_fraction": 0.2,
    "seed": 42,
}

SIMPLE_MODEL = """
import torch.nn as nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(x)
"""

NAN_MODEL = """
import torch.nn as nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(x) * float("nan")
"""

# Scales its output 1000x after the first epoch's forward calls (4 batches
# of 32 training rows / batch_size 8), so epoch 1 trains normally and epoch
# 2's loss explodes to >10x epoch 1's — deterministic, no numeric tuning.
EXPLODING_MODEL = """
import torch.nn as nn

_STEP = {"n": 0}


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        _STEP["n"] += 1
        scale = 1.0 if _STEP["n"] <= 4 else 1000.0
        return self.fc(x) * scale
"""

# Multiplying by the constant 0.0 zeroes every gradient through this path
# by the chain rule, regardless of what fc(x) itself computes — a clean,
# deterministic stand-in for genuinely dead gradients.
DEAD_GRAD_MODEL = """
import torch.nn as nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(x) * 0.0
"""


def test_well_behaved_training_completes_without_false_positives(tmp_path: Path) -> None:
    _write_workspace(tmp_path, SIMPLE_MODEL, {**BASE_CONFIG, "epochs": 5, "lr": 0.01})
    result = _run(tmp_path)

    assert result.returncode == 0, result.stderr
    assert "training complete" in result.stdout
    metrics = _metrics(tmp_path)
    train_losses = [m for m in metrics if m["split"] == "train" and m["name"] == "loss"]
    grad_norms = [m for m in metrics if m["split"] == "sys" and m["name"] == "grad_norm"]
    assert len(train_losses) == 5
    assert len(grad_norms) == 5
    assert all(m["value"] == m["value"] for m in train_losses)  # no NaN (NaN != NaN)


def test_nan_loss_aborts_and_is_classified_as_gradient_explosion(tmp_path: Path) -> None:
    _write_workspace(tmp_path, NAN_MODEL, {**BASE_CONFIG, "epochs": 5, "lr": 0.01})
    result = _run(tmp_path)

    assert result.returncode != 0
    assert "training diverged: loss is nan/inf" in result.stderr
    assert classify_error([result.stderr], result.returncode).slug == "gradient_explosion"


def test_loss_explosion_aborts_and_is_classified_as_gradient_explosion(tmp_path: Path) -> None:
    _write_workspace(tmp_path, EXPLODING_MODEL, {**BASE_CONFIG, "epochs": 5, "lr": 0.01})
    result = _run(tmp_path)

    assert result.returncode != 0
    assert "training diverged: loss exploded" in result.stderr
    assert classify_error([result.stderr], result.returncode).slug == "gradient_explosion"


def test_dead_gradients_abort_after_three_epochs_and_are_classified_as_vanishing(
    tmp_path: Path,
) -> None:
    _write_workspace(tmp_path, DEAD_GRAD_MODEL, {**BASE_CONFIG, "epochs": 6, "lr": 0.01})
    result = _run(tmp_path)

    assert result.returncode != 0
    assert "training stalled: grad_norm=0.0000 for 3 consecutive epochs" in result.stderr
    assert classify_error([result.stderr], result.returncode).slug == "vanishing_gradient"

    metrics = _metrics(tmp_path)
    grad_norms = [m for m in metrics if m["split"] == "sys" and m["name"] == "grad_norm"]
    # Aborts mid-epoch-3 (the third consecutive dead-gradient epoch): 3
    # epochs' worth of grad_norm were emitted, not all 6 configured.
    assert len(grad_norms) == 3
    assert all(m["value"] == 0.0 for m in grad_norms)


@pytest.mark.parametrize("model_source", [NAN_MODEL, EXPLODING_MODEL, DEAD_GRAD_MODEL])
def test_a_diverged_run_still_reports_the_epoch_it_diverged_on(
    tmp_path: Path, model_source: str
) -> None:
    _write_workspace(tmp_path, model_source, {**BASE_CONFIG, "epochs": 6, "lr": 0.01})
    result = _run(tmp_path)

    assert result.returncode != 0
    metrics = _metrics(tmp_path)
    # The run failed before completing every configured epoch, but the epoch(s)
    # up to the divergence were emitted for the chart. A NaN is not a point on
    # it (and cannot be served as JSON), so NaN_MODEL has no loss to show.
    assert metrics and all(math.isfinite(float(str(m["value"]))) for m in metrics)
    train_losses = [m for m in metrics if m["split"] == "train" and m["name"] == "loss"]
    assert len(train_losses) < 6
    assert bool(train_losses) is (model_source != NAN_MODEL)


# --- Resume and convergence -------------------------------------------------

# f0 alone decides the class and the weights start saturated, so the loss and
# every gradient are exactly zero from the first batch: converged, not dead.
CONVERGED_MODEL = """
import torch
import torch.nn as nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)
        with torch.no_grad():
            self.fc.weight.zero_()
            self.fc.weight[:, 0] = torch.tensor([-200.0, 200.0])
            self.fc.bias.copy_(torch.tensor([100.0, -100.0]))

    def forward(self, x):
        return self.fc(x)
"""

# Near-zero loss on the first epoch (4 training batches), then slightly less
# confident: far more than 10x the first loss, still far better than guessing.
WOBBLE_MODEL = """
import torch
import torch.nn as nn

_STEP = {"n": 0}


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        _STEP["n"] += 1
        sign = x[:, :1] * 2 - 1
        confidence = 6.0 if _STEP["n"] <= 5 else 2.0
        return torch.cat([-sign, sign], dim=1) * confidence + self.fc(x) * 1e-3
"""


def _separable_data(tmp_path: Path) -> None:
    rows = [f"{i % 2},0,0,0,{i % 2}" for i in range(N_ROWS)]
    header = ",".join([*FEATURE_COLUMNS, "label"])
    (tmp_path / "data.csv").write_text("\n".join([header, *rows]), encoding="utf-8")


def _state(tmp_path: Path) -> dict[str, Any]:
    state: dict[str, Any] = torch.load(tmp_path / "outputs" / "optimizer.pt", weights_only=True)
    return state


def _prepare_resume(tmp_path: Path, config: dict[str, object], *, optimizer: bool = True) -> None:
    """What the executor does between the two halves of a paused run."""
    shutil.copyfile(tmp_path / "outputs" / "last.pt", tmp_path / "resume.pt")
    if optimizer:
        shutil.copyfile(tmp_path / "outputs" / "optimizer.pt", tmp_path / "resume_optimizer.pt")
    shutil.rmtree(tmp_path / "outputs")
    (tmp_path / "metrics.jsonl").unlink()
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")


def test_resume_restores_the_optimizer_baseline_and_best(tmp_path: Path) -> None:
    config = {**BASE_CONFIG, "epochs": 3, "lr": 0.01}
    _write_workspace(tmp_path, SIMPLE_MODEL, config)
    assert _run(tmp_path).returncode == 0
    before = _state(tmp_path)

    _prepare_resume(tmp_path, {**config, "epochs": 6, "start_epoch": 3, "lr": 0.005})
    result = _run(tmp_path)
    assert result.returncode == 0, result.stderr
    after = _state(tmp_path)

    # Adam's own step count: 4 batches x 6 epochs, not 4 x 3 from a cold restart.
    assert {float(s["step"]) for s in after["optimizer"]["state"].values()} == {24.0}
    assert after["optimizer"]["param_groups"][0]["lr"] == 0.005
    assert after["first_train_loss"] == before["first_train_loss"]
    assert after["best"]["score"] >= before["best"]["score"]


def test_resume_without_saved_optimizer_state_still_works(tmp_path: Path) -> None:
    config = {**BASE_CONFIG, "epochs": 2, "lr": 0.01}
    _write_workspace(tmp_path, SIMPLE_MODEL, config)
    assert _run(tmp_path).returncode == 0

    _prepare_resume(tmp_path, {**config, "epochs": 4, "start_epoch": 2}, optimizer=False)
    result = _run(tmp_path)

    assert result.returncode == 0, result.stderr
    assert [m["step"] for m in _metrics(tmp_path) if m["name"] == "grad_norm"] == [3, 4]


def test_a_real_explosion_after_resume_is_still_caught(tmp_path: Path) -> None:
    config = {**BASE_CONFIG, "epochs": 1, "lr": 0.01}
    _write_workspace(tmp_path, EXPLODING_MODEL, config)
    assert _run(tmp_path).returncode == 0

    _prepare_resume(tmp_path, {**config, "epochs": 5, "start_epoch": 1})
    result = _run(tmp_path)

    assert result.returncode != 0
    assert "training diverged: loss exploded" in result.stderr


def test_a_tiny_first_loss_does_not_turn_wobble_into_divergence(tmp_path: Path) -> None:
    _write_workspace(tmp_path, WOBBLE_MODEL, {**BASE_CONFIG, "epochs": 3, "lr": 0.01})
    _separable_data(tmp_path)
    result = _run(tmp_path)

    assert result.returncode == 0, result.stderr
    losses = [float(str(m["value"])) for m in _metrics(tmp_path)
              if m["split"] == "train" and m["name"] == "loss"]
    assert losses[1] > losses[0] * 10  # the old rule would have failed this run


def test_a_converged_model_is_not_reported_as_stalled(tmp_path: Path) -> None:
    _write_workspace(tmp_path, CONVERGED_MODEL, {**BASE_CONFIG, "epochs": 5, "lr": 0.01})
    _separable_data(tmp_path)
    result = _run(tmp_path)

    assert result.returncode == 0, result.stderr
    grad_norms = [m["value"] for m in _metrics(tmp_path) if m["name"] == "grad_norm"]
    assert grad_norms == [0.0] * 5


TEXT_MODEL = """
import torch.nn as nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(20, 4)
        self.fc = nn.Linear(16, 2)

    def forward(self, x):
        return self.fc(self.emb(x).flatten(1))
"""


def test_text_trainer_resumes_the_optimizer_too(tmp_path: Path) -> None:
    config = {**BASE_CONFIG, "epochs": 2, "lr": 0.01, "seq_len": 4, "vocab_size": 20}
    _write_workspace(tmp_path, TEXT_MODEL, config)
    (tmp_path / "train.py").write_text(TRAIN_TEXT, encoding="utf-8")
    rows = [json.dumps({"text": f"word{i % 3} word{i % 5}", "label": i % 2}) for i in range(40)]
    (tmp_path / "data.jsonl").write_text("\n".join(rows), encoding="utf-8")
    assert _run(tmp_path).returncode == 0

    _prepare_resume(tmp_path, {**config, "epochs": 3, "start_epoch": 2})
    result = _run(tmp_path)

    assert result.returncode == 0, result.stderr
    assert {float(s["step"]) for s in _state(tmp_path)["optimizer"]["state"].values()} == {12.0}


# --- A pause can kill the trainer anywhere ------------------------------------

# SIMPLE_MODEL that kills its own process at the file operation named by
# KILL_AT="<mid|before|after>:<path>:<occurrence>".
KILLABLE_MODEL = SIMPLE_MODEL + """
import os

import torch

_SEEN = {}
_replace, _save = os.replace, torch.save


def _due(when, path):
    key = f"{when}:{path}"
    _SEEN[key] = _SEEN.get(key, 0) + 1
    return os.environ.get("KILL_AT") == f"{key}:{_SEEN[key]}"


def replace(source, target):
    if _due("before", target):
        os._exit(9)
    _replace(source, target)
    if _due("after", target):
        os._exit(9)


def save(value, path):
    if _due("mid", path):
        with open(path, "wb") as fh:
            fh.write(b"half a fi")
        os._exit(9)
    _save(value, path)


os.replace, torch.save = replace, save
"""


def _epochs_reported(tmp_path: Path) -> list[int]:
    return [int(str(m["step"])) for m in _metrics(tmp_path)
            if m["split"] == "train" and m["name"] == "loss"]


@pytest.mark.parametrize(
    "kill_at",
    [
        "mid:outputs/optimizer.pt.tmp:2",
        "before:outputs/optimizer.pt:2",
        "after:outputs/optimizer.pt:2",
        "mid:outputs/best.pt.tmp:2",
        "mid:outputs/last.pt.tmp:2",
        "after:outputs/last.pt:2",  # everything saved, nothing reported yet
    ],
)
def test_any_kill_point_leaves_a_consistent_resumable_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kill_at: str
) -> None:
    config = {**BASE_CONFIG, "epochs": 3, "lr": 0.01}
    _write_workspace(tmp_path, KILLABLE_MODEL, config)
    monkeypatch.setenv("KILL_AT", kill_at)
    assert _run(tmp_path).returncode == 9
    monkeypatch.delenv("KILL_AT")

    # What the executor would upload: whole files only, never a truncated one.
    outputs = tmp_path / "outputs"
    for path in outputs.glob("*.pt"):
        torch.load(path, weights_only=True)
    reported = max(_epochs_reported(tmp_path))
    assert reported <= _state(tmp_path)["epoch"]  # never ahead of the state

    shutil.copyfile(outputs / "last.pt", tmp_path / "resume.pt")
    shutil.copyfile(outputs / "optimizer.pt", tmp_path / "resume_optimizer.pt")
    shutil.rmtree(outputs)
    (tmp_path / "config.json").write_text(
        json.dumps({**config, "start_epoch": reported}), encoding="utf-8"
    )
    result = _run(tmp_path)

    assert result.returncode == 0, result.stderr
    assert _epochs_reported(tmp_path) == [1, 2, 3]  # none skipped, none twice
    best = torch.load(outputs / "best.pt", weights_only=True)
    for name, value in _state(tmp_path)["best_model"].items():
        assert torch.equal(best[name], value)


@pytest.mark.parametrize(("known_score", "replaces"), [(None, False), (2.0, False), (-1.0, True)])
def test_a_resume_without_saved_progress_cannot_clobber_a_better_best(
    tmp_path: Path, known_score: float | None, replaces: bool
) -> None:
    config = {**BASE_CONFIG, "epochs": 2, "lr": 0.01}
    _write_workspace(tmp_path, SIMPLE_MODEL, config)
    assert _run(tmp_path).returncode == 0
    known = None if known_score is None else {
        "score": known_score, "name": "val_accuracy", "value": known_score, "step": 1
    }
    resumed = {**config, "epochs": 3, "start_epoch": 2, "best_metric": known}
    _prepare_resume(tmp_path, resumed, optimizer=False)

    result = _run(tmp_path)

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "outputs" / "best.pt").exists() is replaces
    summary = json.loads((tmp_path / "outputs" / "summary.json").read_text(encoding="utf-8"))
    if not replaces:
        assert summary["best"] == known

    # And it stays that way across the next pause, which does save progress.
    if known_score is None:
        _prepare_resume(tmp_path, {**resumed, "epochs": 4, "start_epoch": 3})
        assert _run(tmp_path).returncode == 0
        assert not (tmp_path / "outputs" / "best.pt").exists()


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_a_nan_in_a_validation_row_stops_the_run_with_a_clear_message(
    tmp_path: Path, task: str
) -> None:
    config = {**BASE_CONFIG, "task": task, "epochs": 2, "lr": 0.01}
    model = SIMPLE_MODEL if task == "classification" else SIMPLE_MODEL.replace("4, 2", "4, 1")
    _write_workspace(tmp_path, model, config)
    val_row = torch.randperm(N_ROWS, generator=torch.Generator().manual_seed(42)).tolist()[0]
    data = (tmp_path / "data.csv").read_text(encoding="utf-8").splitlines()
    data[val_row + 1] = "," + data[val_row + 1].split(",", 1)[1]  # one missing feature
    (tmp_path / "data.csv").write_text("\n".join(data), encoding="utf-8")

    result = _run(tmp_path)

    assert result.returncode != 0
    assert "validation loss is nan/inf at epoch 1" in result.stderr
    assert classify_error([result.stderr], result.returncode).slug == "config_error"
    assert "NaN" not in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8")


OVERFLOWS_IN_EVAL_MODEL = """
import torch.nn as nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        out = self.fc(x)
        return out if self.training else out * float("inf")
"""


def test_a_model_that_overflows_on_clean_validation_rows_is_not_a_data_problem(
    tmp_path: Path,
) -> None:
    _write_workspace(tmp_path, OVERFLOWS_IN_EVAL_MODEL, {**BASE_CONFIG, "epochs": 2, "lr": 0.01})
    result = _run(tmp_path)

    assert result.returncode != 0
    assert "validation loss is nan/inf at epoch 1 (the data is finite" in result.stderr
    assert classify_error([result.stderr], result.returncode).slug == "gradient_explosion"
