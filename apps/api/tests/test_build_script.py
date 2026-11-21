"""The deploy export/parity script (R3.3, deploy/build_script.py). Runs it
as a genuine subprocess with real torch/onnxruntime — no mocking of the
export or the parity math — against synthetic models, mirroring
test_train_script_divergence.py's pattern for the trainer.

The bad-parity case uses `torch.onnx.is_in_onnx_export()` (a real PyTorch
flag meant for exactly this: code that needs to behave differently during
ONNX tracing) to deterministically simulate a model whose ONNX export
silently computes a different answer than its TorchScript export — the
exact failure mode nothing checked before this round's fix, and one that's
otherwise impractical to force reliably (real ONNX op incompatibilities are
torch-version-specific and not something a test should depend on)."""

import json
import subprocess
import sys
from pathlib import Path

from studio_api.deploy.build_script import EXPORT_SCRIPT

GOOD_MODEL = """
import torch.nn as nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(x)
"""

# Deliberately wrong only during ONNX export, via the real flag PyTorch
# exposes for exactly this — TorchScript tracing sees the correct path.
ONNX_DIVERGENT_MODEL = """
import torch
import torch.nn as nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        out = self.fc(x)
        if torch.onnx.is_in_onnx_export():
            return out * 0.0  # silently wrong, only under ONNX export
        return out
"""


def _write_workspace(tmp_path: Path, model_source: str) -> Path:
    import torch
    import torch.nn as nn

    (tmp_path / "model.py").write_text(model_source, encoding="utf-8")
    (tmp_path / "outputs").mkdir()
    (tmp_path / "export_config.json").write_text(
        json.dumps({"entrypoint": "model.py:Net", "input_shape": [4], "vocab_size": None})
    )

    # Both model sources above wrap nn.Linear(4, 2) as self.fc — match that
    # structure so the saved state_dict's keys ("fc.weight"/"fc.bias") line
    # up with what the real Net class loads.
    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(4, 2)

    torch.save(Net().state_dict(), tmp_path / "checkpoint.pt")
    return tmp_path


def _run(tmp_path: Path) -> dict[str, object]:
    (tmp_path / "export.py").write_text(EXPORT_SCRIPT, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "export.py", str(tmp_path)],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    report_line = next(
        line for line in proc.stdout.splitlines() if line.startswith("STUDIO_EXPORT_REPORT ")
    )
    return json.loads(report_line[len("STUDIO_EXPORT_REPORT ") :])


def test_a_correct_model_exports_and_verifies_both_formats(tmp_path: Path) -> None:
    _write_workspace(tmp_path, GOOD_MODEL)
    report = _run(tmp_path)

    assert report["ok"] is True
    assert report["onnx_included"] is True
    assert report["torchscript_parity_max_abs"] < 1e-4
    assert isinstance(report["onnx_parity_max_abs"], float)
    assert report["onnx_parity_max_abs"] < 1e-4
    assert (tmp_path / "outputs" / "model.ts").exists()
    assert (tmp_path / "outputs" / "model.onnx").exists()


def test_onnx_divergence_excludes_the_file_but_does_not_fail_the_build(tmp_path: Path) -> None:
    """Serving (deploy/inference.py) only ever loads the TorchScript
    artifact — ONNX is solely for the self-host bundle and external
    runtimes — so a broken ONNX export must drop the file, not fail the
    whole deployment the way a broken TorchScript export does."""
    _write_workspace(tmp_path, ONNX_DIVERGENT_MODEL)
    report = _run(tmp_path)

    assert report["ok"] is True  # TorchScript itself is fine
    assert report["torchscript_parity_max_abs"] < 1e-4
    assert report["onnx_included"] is False
    assert isinstance(report["onnx_parity_max_abs"], float)
    assert report["onnx_parity_max_abs"] > 1e-4  # measured, and it's bad
    assert (tmp_path / "outputs" / "model.ts").exists()
    assert not (tmp_path / "outputs" / "model.onnx").exists()  # removed, not shipped
