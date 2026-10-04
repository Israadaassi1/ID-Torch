"""Trainer device/AMP/early-stopping (R2.3, FR-6.3, FR-7.2). Runs the real
generated trainer script as a subprocess against synthetic data and real
torch — no DB, no Celery, no mocking of the numerics. This machine has no
CUDA, so only the CPU/no-AMP code path actually executes here; the CUDA
branch (torch.autocast/GradScaler enabled) is exercised by code review and
by GradScaler's own documented enabled=False no-op contract, which is what
keeps this CPU run behaviorally identical to before R2.3."""

import json
import os
import subprocess
import sys
from pathlib import Path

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

# A tiny (never-zero, so R2.2's dead-gradient check stays quiet) learnable
# contribution dominated by a fixed decision. The classification outcome is
# therefore identical every epoch regardless of how fc's weights move, so
# validation accuracy provably can't improve after epoch 1 — deterministic,
# rather than hoping real training dynamics happen to plateau.
PLATEAU_MODEL = """
import torch
import torch.nn as nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(x) * 0.01 + torch.tensor([5.0, -5.0])
"""


def test_training_still_completes_on_cpu_with_the_device_and_amp_code_paths_added(
    tmp_path: Path,
) -> None:
    _write_workspace(tmp_path, SIMPLE_MODEL, {**BASE_CONFIG, "epochs": 5, "lr": 0.01})
    result = _run(tmp_path)

    assert result.returncode == 0, result.stderr
    assert "training complete" in result.stdout
    metrics = _metrics(tmp_path)
    train_losses = [m for m in metrics if m["split"] == "train" and m["name"] == "loss"]
    assert len(train_losses) == 5


def test_lr_and_epochs_without_improvement_are_emitted_every_epoch(tmp_path: Path) -> None:
    _write_workspace(tmp_path, SIMPLE_MODEL, {**BASE_CONFIG, "epochs": 3, "lr": 0.025})
    result = _run(tmp_path)

    assert result.returncode == 0, result.stderr
    metrics = _metrics(tmp_path)
    lrs = [m for m in metrics if m["split"] == "sys" and m["name"] == "lr"]
    stalls = [
        m for m in metrics if m["split"] == "sys" and m["name"] == "epochs_without_improvement"
    ]
    assert len(lrs) == 3
    assert all(m["value"] == 0.025 for m in lrs)
    assert len(stalls) == 3


def test_early_stopping_stops_training_once_patience_is_exceeded(tmp_path: Path) -> None:
    _write_workspace(
        tmp_path,
        PLATEAU_MODEL,
        {**BASE_CONFIG, "epochs": 10, "lr": 0.01, "early_stop_patience": 2},
    )
    result = _run(tmp_path)

    assert result.returncode == 0, result.stderr
    assert "early stopping: no improvement for 2 epochs (patience=2)" in result.stdout
    metrics = _metrics(tmp_path)
    train_losses = [m for m in metrics if m["split"] == "train" and m["name"] == "loss"]
    # Epoch 1 sets "best"; epochs 2 and 3 fail to beat it (patience=2) — 3
    # epochs trained, not the configured 10.
    assert len(train_losses) == 3


def test_early_stopping_is_opt_in_and_off_by_default(tmp_path: Path) -> None:
    # The same plateauing model, but without early_stop_patience set — must
    # run every configured epoch, same as before R2.3 existed.
    _write_workspace(tmp_path, PLATEAU_MODEL, {**BASE_CONFIG, "epochs": 5, "lr": 0.01})
    result = _run(tmp_path)

    assert result.returncode == 0, result.stderr
    assert "early stopping" not in result.stdout
    metrics = _metrics(tmp_path)
    train_losses = [m for m in metrics if m["split"] == "train" and m["name"] == "loss"]
    assert len(train_losses) == 5
