"""Trainer divergence detection (FR-7.4, R2.2). Runs the real generated
trainer script as a subprocess against synthetic data and real torch — no
DB, no Celery, no mocking of the numerics. Verifies both that genuine
divergence is caught (and lands in stderr for the debugger's rule-based
classifier to recognize) and that ordinary, well-behaved training is left
alone (no false positives)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from studio_api.training.debugger import classify_error
from studio_api.training.train_script import TRAIN_TABULAR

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
    # The run failed before completing every configured epoch, but at least
    # the epoch(s) leading up to the divergence were emitted for the chart.
    train_losses = [m for m in metrics if m["split"] == "train" and m["name"] == "loss"]
    assert 1 <= len(train_losses) < 6
