"""The prediction-inspector subprocess script (R1.1, explain/predict_script.py).
Runs the real generated script as a genuine subprocess against a real torch
checkpoint — no DB, no mocking of the model-loading or inference path —
confirming the move off in-process `exec_module` didn't change behavior,
and that a model error surfaces as a clean subprocess failure rather than
corrupting the result file."""

import base64
import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from studio_api.explain.predict_script import PREDICT_SCRIPT

TABULAR_MODEL = """
import torch
import torch.nn as nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3, 2)

    def forward(self, x):
        return self.fc(x)
"""

BROKEN_ENTRYPOINT_MODEL = """
import torch.nn as nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3, 2)

    def forward(self, x):
        return self.fc(x)
"""


CNN_MODEL = """
import torch.nn as nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.head = nn.Linear(4 * 8 * 8, 2)

    def forward(self, x):
        return self.head(nn.functional.relu(self.conv(x)).flatten(1))
"""


def _write_checkpoint(workspace: Path, state: dict[str, object]) -> None:
    import torch

    torch.save(state, workspace / "checkpoint.pt")


def _run(workspace: Path, inputs: dict[str, object]) -> subprocess.CompletedProcess[str]:
    (workspace / "predict_runner.py").write_text(PREDICT_SCRIPT, encoding="utf-8")
    (workspace / "inputs.json").write_text(json.dumps(inputs), encoding="utf-8")
    return subprocess.run(
        [sys.executable, "predict_runner.py"],
        cwd=workspace, capture_output=True, text=True, timeout=60,
    )


def test_tabular_prediction_matches_a_direct_forward_pass(tmp_path: Path) -> None:
    import torch
    import torch.nn as nn

    (tmp_path / "model.py").write_text(TABULAR_MODEL, encoding="utf-8")

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(3, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)  # type: ignore[no-any-return]

    model = Net()
    _write_checkpoint(tmp_path, model.state_dict())

    sample = [0.1, 0.2, 0.3]
    with torch.no_grad():
        expected_probs = torch.softmax(model(torch.tensor([sample])), dim=-1)[0].tolist()
    expected_class = int(max(range(2), key=lambda i: expected_probs[i]))

    proc = _run(tmp_path, {"mode": "tabular", "entrypoint": "model.py:Net", "inputs": sample})
    assert proc.returncode == 0, proc.stderr

    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert result["predicted_class"] == expected_class
    assert result["probabilities"] == [round(p, 4) for p in expected_probs]
    assert abs(sum(result["probabilities"]) - 1.0) < 1e-3


def test_an_unknown_entrypoint_attribute_fails_the_subprocess_not_silently(
    tmp_path: Path,
) -> None:
    """A real failure mode: the registered entrypoint points at a class
    that doesn't exist in this version's model.py (e.g. stale metadata).
    Must surface as a clean nonzero exit with no result.json, which
    predict.py maps to a 409 — never a half-written or misleading result."""
    import torch.nn as nn

    (tmp_path / "model.py").write_text(BROKEN_ENTRYPOINT_MODEL, encoding="utf-8")
    _write_checkpoint(tmp_path, nn.Linear(3, 2).state_dict())

    proc = _run(
        tmp_path,
        {"mode": "tabular", "entrypoint": "model.py:NoSuchClass", "inputs": [0.1, 0.2, 0.3]},
    )
    assert proc.returncode != 0
    assert "NoSuchClass" in proc.stderr or "AttributeError" in proc.stderr
    assert not (tmp_path / "result.json").exists()


TEXT_MODEL = """
import torch
import torch.nn as nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(50, 8)
        self.enc1 = nn.TransformerEncoderLayer(
            d_model=8, nhead=2, dim_feedforward=16, batch_first=True
        )
        self.enc2 = nn.TransformerEncoderLayer(
            d_model=8, nhead=2, dim_feedforward=16, batch_first=True
        )
        self.head = nn.Linear(8, 2)

    def forward(self, x):
        x = self.emb(x)
        x = self.enc1(x)
        x = self.enc2(x)
        x = x.mean(dim=1)
        return self.head(x)
"""


def _write_text_fixture(workspace: Path) -> None:
    import torch

    (workspace / "model.py").write_text(TEXT_MODEL, encoding="utf-8")
    vocab = {"<pad>": 0, "<unk>": 1, "hello": 2, "world": 3, "pytorch": 4}
    (workspace / "vocab.json").write_text(
        json.dumps({"vocab": vocab, "classes": ["a", "b"], "seq_len": 6}), encoding="utf-8"
    )
    torch.manual_seed(0)

    class Net(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(50, 8)
            self.enc1 = torch.nn.TransformerEncoderLayer(
                d_model=8, nhead=2, dim_feedforward=16, batch_first=True
            )
            self.enc2 = torch.nn.TransformerEncoderLayer(
                d_model=8, nhead=2, dim_feedforward=16, batch_first=True
            )
            self.head = torch.nn.Linear(8, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.emb(x)
            x = self.enc1(x)
            x = self.enc2(x)
            x = x.mean(dim=1)
            return self.head(x)  # type: ignore[no-any-return]

    model = Net()
    model.eval()
    torch.save(model.state_dict(), workspace / "checkpoint.pt")


def test_text_attention_explanation_has_every_layer_and_head(tmp_path: Path) -> None:
    _write_text_fixture(tmp_path)

    proc = _run(
        tmp_path,
        {
            "mode": "text", "entrypoint": "model.py:Net", "text": "hello world pytorch",
            "explain_method": "attention",
        },
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))

    assert result["tokens"] == ["hello", "world", "pytorch", "<pad>", "<pad>", "<pad>"]
    assert len(result["layers"]) == 2  # enc1, enc2
    for layer in result["layers"]:
        assert len(layer["heads"]) == 2  # nhead=2
        for head in layer["heads"]:
            assert len(head["attention"]) == 6  # seq_len
            assert abs(sum(head["attention"]) - 1.0) < 1e-3
        assert layer["attention_mean"] == result["layers"][layer["layer_index"]]["attention_mean"]
    # The top-level "attention" is the last layer's across-heads mean (back-compat default).
    assert result["attention"] == result["layers"][-1]["attention_mean"]


def test_text_prediction_without_explain_method_has_no_attention_fields(
    tmp_path: Path,
) -> None:
    _write_text_fixture(tmp_path)
    proc = _run(
        tmp_path, {"mode": "text", "entrypoint": "model.py:Net", "text": "hello world"}
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert "layers" not in result
    assert "attention" not in result
    assert "tokens" not in result


def test_text_attention_matches_the_explain_worker_implementation(tmp_path: Path) -> None:
    """The two copies of this algorithm (explain/explain_script.py for the
    precomputed per-class samples, explain/predict_script.py for the
    inspected sample — duplicated, not imported, since neither script has a
    studio_api import of its own) must produce bit-identical numbers for the
    same model/input, or the two explanation views would silently disagree
    with each other.

    Both sides run as real subprocesses: since R1.1 moved the worker's own
    copy into a script string too, there is no longer an importable
    in-process function to compare against — and running both the way they
    actually run is the stronger check anyway."""
    from studio_api.explain.explain_script import EXPLAIN_SCRIPT

    text = "hello world pytorch"
    _write_text_fixture(tmp_path)
    (tmp_path / "data.jsonl").write_text(
        json.dumps({"text": text, "label": "a"}) + "\n", encoding="utf-8"
    )

    proc = _run(
        tmp_path,
        {
            "mode": "text", "entrypoint": "model.py:Net", "text": text,
            "explain_method": "attention",
        },
    )
    assert proc.returncode == 0, proc.stderr
    predict_result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))

    (tmp_path / "explain_runner.py").write_text(EXPLAIN_SCRIPT, encoding="utf-8")
    (tmp_path / "inputs.json").write_text(
        json.dumps(
            {
                "modality": "text", "method": "attention",
                "entrypoint": "model.py:Net", "seq_len": 6,
            }
        ),
        encoding="utf-8",
    )
    worker_proc = subprocess.run(
        [sys.executable, "explain_runner.py"],
        cwd=tmp_path, capture_output=True, text=True, timeout=300,
    )
    assert worker_proc.returncode == 0, worker_proc.stderr
    worker_result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))

    assert worker_result["samples"][0]["tokens"] == predict_result["tokens"]
    assert worker_result["samples"][0]["layers"] == predict_result["layers"]


def test_grad_cam_pp_explains_an_inspected_image_sample(tmp_path: Path) -> None:
    """The inspector's own Grad-CAM++ path (FR-11.5). The only image
    explanation covered here before was the no-Conv2d *failure*, so this is
    also the first passing-case test for the inspector's heatmap pipeline."""
    import base64
    import io as _io

    import torch
    import torch.nn as nn
    from PIL import Image

    (tmp_path / "model.py").write_text(CNN_MODEL, encoding="utf-8")

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 4, 3, padding=1)
            self.head = nn.Linear(4 * 8 * 8, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            flat = nn.functional.relu(self.conv(x)).flatten(1)
            return self.head(flat)  # type: ignore[no-any-return]

    torch.manual_seed(0)
    _write_checkpoint(tmp_path, Net().state_dict())

    buffer = _io.BytesIO()
    Image.new("RGB", (8, 8), color=(10, 120, 200)).save(buffer, format="PNG")
    image_base64 = base64.b64encode(buffer.getvalue()).decode()

    proc = _run(
        tmp_path,
        {
            "mode": "image",
            "entrypoint": "model.py:Net",
            "image_base64": image_base64,
            "input_shape": [3, 8, 8],
            "classes": ["a", "b"],
            "explain_method": "grad_cam_pp",
        },
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert result.get("validation_error") is None
    prefix = "data:image/png;base64,"
    assert result["heatmap_png"].startswith(prefix)
    assert base64.b64decode(result["heatmap_png"][len(prefix):])[:8] == b"\x89PNG\r\n\x1a\n"


def test_grad_cam_pp_matches_the_explain_worker_implementation(tmp_path: Path) -> None:
    """Grad-CAM++ is hand-rolled (captum has no LayerGradCamPlusPlus), and
    like the attention algorithm above it exists in two copies — one per
    script, duplicated rather than imported because neither script may
    import studio_api. Comparing the two functions directly on one model is
    what stops them drifting: a divergence would mean the heatmap on the
    sample inspector disagreed with the one on the explanation page for the
    same model and the same pixels."""
    import runpy

    import torch
    import torch.nn as nn

    from studio_api.explain.explain_script import EXPLAIN_SCRIPT

    def load(source: str, filename: str, inputs: dict[str, object]) -> dict[str, object]:
        directory = tmp_path / filename
        directory.mkdir()
        (directory / "inputs.json").write_text(json.dumps(inputs), encoding="utf-8")
        (directory / "script.py").write_text(source, encoding="utf-8")
        return runpy.run_path(str(directory / "script.py"), run_name="loaded_for_testing")

    worker = load(EXPLAIN_SCRIPT, "worker", {})
    inspector = load(PREDICT_SCRIPT, "inspector", {})

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 4, 3, padding=1)
            self.head = nn.Linear(4 * 8 * 8, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            flat = nn.functional.relu(self.conv(x)).flatten(1)
            return self.head(flat)  # type: ignore[no-any-return]

    torch.manual_seed(0)
    model = Net()
    torch.manual_seed(1)
    sample = torch.rand(1, 3, 8, 8, requires_grad=True)

    from_worker = worker["grad_cam_pp_heat"](model, sample, model.conv, 1, (8, 8))
    from_inspector = inspector["_grad_cam_pp_heat"](model, sample, model.conv, 1, (8, 8))

    assert from_worker.shape == from_inspector.shape == (8, 8)
    assert from_worker.tolist() == from_inspector.tolist()  # bit-identical, not close
    # And it attributed something: an all-zero heatmap would compare equal
    # too, and would mean neither implementation ran.
    assert float(from_worker.max()) > 0.0


def test_grad_cam_without_a_conv_layer_is_reported_as_a_validation_error(
    tmp_path: Path,
) -> None:
    """The one error path the script deliberately catches and reports via
    result.json instead of a bare traceback — predict.py maps this to a
    422, since it's a request-shape problem (grad_cam only applies to
    CNNs), not a server or model failure."""
    import base64
    import io

    import torch
    import torch.nn as nn
    from PIL import Image

    (tmp_path / "model.py").write_text(TABULAR_MODEL, encoding="utf-8")

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(3, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)  # type: ignore[no-any-return]

    _write_checkpoint(tmp_path, Net().state_dict())

    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), color=(10, 20, 30)).save(buffer, format="PNG")
    image_base64 = base64.b64encode(buffer.getvalue()).decode()

    proc = _run(
        tmp_path,
        {
            "mode": "image",
            "entrypoint": "model.py:Net",
            "image_base64": image_base64,
            "input_shape": [3, 8, 8],
            "classes": ["a", "b"],
            "explain_method": "grad_cam",
        },
    )
    # The script's own ValueError path writes result.json and exits 0 —
    # predict.py (not this script) is what turns that into an HTTP 422.
    assert proc.returncode == 0, proc.stderr
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert result.get("validation_error") is True
    assert "Conv2d" in result["error"]


# Answers a fixed grid: one sure box, one weaker overlapping it, one unsure.
GRID_MODEL = """
import torch
import torch.nn as nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.grid = nn.Parameter(torch.zeros(7, 2, 2))

    def forward(self, x):
        return self.grid[None].expand(len(x), -1, -1, -1)
"""


def _picture() -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (40, 20), (10, 200, 30)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def _regions(tmp_path: Path, mode: str, grid: Any, image: str | None = None) -> dict[str, Any]:
    (tmp_path / "model.py").write_text(GRID_MODEL, encoding="utf-8")
    _write_checkpoint(tmp_path, {"grid": grid})
    result = _run(
        tmp_path,
        {"mode": mode, "entrypoint": "model.py:Net", "classes": ["cat", "dog"],
         "image_base64": image or _picture(), "input_shape": [3, 2, 2]},
    )
    assert result.returncode == 0, result.stderr
    answer: dict[str, Any] = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    return answer


def test_detection_returns_sure_boxes_once_with_their_class(tmp_path: Path) -> None:
    import torch

    grid = torch.zeros(7, 2, 2)
    grid[0] = -10.0  # nothing in most cells
    grid[0, 0, 0], grid[6, 0, 0] = 8.0, 8.0  # a dog, half the image in size
    grid[1, 0, 0] = 9.0  # its centre at the right edge of the first cell
    grid[0, 0, 1], grid[6, 0, 1] = 4.0, 8.0  # the same dog, seen by the next cell
    grid[1, 0, 1] = -9.0
    answer = _regions(tmp_path, "detection", grid)

    assert [box["label"] for box in answer["boxes"]] == ["dog"]
    assert answer["predicted_class"] == "dog"
    left, top, right, bottom = answer["boxes"][0]["box"]
    assert (left, top, right, bottom) == pytest.approx((0.25, 0.0, 0.75, 0.5), abs=0.01)
    assert answer["boxes"][0]["confidence"] > 0.99

    grid[0] = -10.0
    nothing = _regions(tmp_path, "detection", grid)
    assert nothing["boxes"] == [] and nothing["predicted_class"] is None


def test_segmentation_paints_every_class_but_the_background(tmp_path: Path) -> None:
    import torch

    grid = torch.zeros(7, 2, 2)
    grid[0] = 5.0
    grid[1, 0, 0] = 20.0
    answer = _regions(tmp_path, "segmentation", grid)

    assert [(r["label"], r["share"]) for r in answer["regions"]] == [("cat", 0.75), ("dog", 0.25)]
    assert answer["regions"][0]["color"] is None
    painted, original = (
        Image.open(io.BytesIO(base64.b64decode(answer[key].split(",")[1])))
        for key in ("overlay_png", "original_png")
    )
    assert painted.getpixel((0, 0)) != original.getpixel((0, 0))
    assert painted.getpixel((1, 1)) == original.getpixel((1, 1))


def test_regions_say_what_is_wrong_with_the_input_or_the_answer(tmp_path: Path) -> None:
    import torch

    for grid, image, said in (
        (torch.zeros(7, 2, 2), base64.b64encode(b"not an image").decode(), "not an image"),
        (torch.full((7, 2, 2), float("nan")), None, "infinite or missing"),
    ):
        answer = _regions(tmp_path, "segmentation", grid, image)
        assert answer["validation_error"] is True and said in answer["error"]
