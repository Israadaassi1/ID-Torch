"""The explainability-worker subprocess script (R1.1, explain/explain_script.py).

Runs the real generated script as a genuine subprocess against real torch
checkpoints — no DB, no storage, no mocking of model loading or inference —
covering each modality's dispatch branch, confirming the move off in-process
`exec_module` didn't change the numbers, and pinning the two failure shapes
the worker depends on: a deliberate validation error reported *through*
result.json, and a real model failure surfacing as a nonzero exit.

The DB-backed tests in test_explain.py exercise the same code through the
whole job, but need Postgres and MinIO; these need neither.
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from studio_api.explain.explain_script import EXPLAIN_SCRIPT

TABULAR_MODEL = """
import torch.nn as nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Linear(2, 4)
        self.head = nn.Linear(4, 2)

    def forward(self, x):
        return self.head(nn.functional.relu(self.body(x)))
"""

CNN_MODEL = """
import torch.nn as nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 4, 3, padding=1)
        self.conv2 = nn.Conv2d(4, 4, 3, padding=1)
        self.head = nn.Linear(4 * 8 * 8, 2)

    def forward(self, x):
        x = nn.functional.relu(self.conv1(x))
        x = nn.functional.relu(self.conv2(x))
        return self.head(x.flatten(1))
"""

MLP_NO_CONV_MODEL = """
import torch.nn as nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(3 * 8 * 8, 2)

    def forward(self, x):
        return self.head(x.flatten(1))
"""


def _run(workspace: Path, inputs: dict[str, Any]) -> subprocess.CompletedProcess[str]:
    (workspace / "explain_runner.py").write_text(EXPLAIN_SCRIPT, encoding="utf-8")
    (workspace / "inputs.json").write_text(json.dumps(inputs), encoding="utf-8")
    return subprocess.run(
        [sys.executable, "explain_runner.py"],
        cwd=workspace, capture_output=True, text=True, timeout=600,
    )


def _result(workspace: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((workspace / "result.json").read_text(encoding="utf-8"))
    return loaded


def _informative_csv(rows: int = 60) -> str:
    """f1 separates the classes; f2 is noise — the same shape of fixture
    test_explain.py builds, so permutation importance has a known answer."""
    import random

    rng = random.Random(5)
    lines = ["f1,f2,label"]
    for _ in range(rows):
        cls = rng.choice([0, 1])
        f1 = rng.uniform(0, 1) if cls == 0 else rng.uniform(4, 5)
        lines.append(f"{f1:.3f},{rng.uniform(0, 5):.3f},{'a' if cls == 0 else 'b'}")
    return "\n".join(lines) + "\n"


def _write_tabular_fixture(workspace: Path) -> Any:
    """A model actually trained to separate the two classes — permutation
    importance over an untrained model would rank features by noise."""
    import torch
    import torch.nn as nn

    (workspace / "model.py").write_text(TABULAR_MODEL, encoding="utf-8")
    (workspace / "data.csv").write_text(_informative_csv(), encoding="utf-8")

    torch.manual_seed(0)

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.body = nn.Linear(2, 4)
            self.head = nn.Linear(4, 2)

        def forward(self, x: Any) -> Any:
            return self.head(nn.functional.relu(self.body(x)))

    import pandas as pd

    frame = pd.read_csv(workspace / "data.csv")
    x = torch.tensor(frame[["f1", "f2"]].to_numpy(dtype="float32"))
    y = torch.tensor([0 if v == "a" else 1 for v in frame["label"]], dtype=torch.long)

    model = Net()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    for _ in range(120):
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
    model.eval()
    torch.save(model.state_dict(), workspace / "checkpoint.pt")
    return model


def _write_image_fixture(workspace: Path, model_source: str = CNN_MODEL) -> None:
    import torch
    import torch.nn as nn
    from PIL import Image

    (workspace / "model.py").write_text(model_source, encoding="utf-8")
    for class_index, class_name in enumerate(["cat", "dog"]):
        class_dir = workspace / "images" / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for i in range(2):
            # Deterministic, visibly different per class — no randomness.
            shade = 40 + class_index * 120 + i * 10
            Image.new("RGB", (8, 8), (shade, shade // 2, 255 - shade)).save(
                class_dir / f"{i}.png"
            )

    torch.manual_seed(0)
    if "Conv2d" in model_source:

        class Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv1 = nn.Conv2d(3, 4, 3, padding=1)
                self.conv2 = nn.Conv2d(4, 4, 3, padding=1)
                self.head = nn.Linear(4 * 8 * 8, 2)

            def forward(self, x: Any) -> Any:
                x = nn.functional.relu(self.conv1(x))
                x = nn.functional.relu(self.conv2(x))
                return self.head(x.flatten(1))

        model: nn.Module = Net()
    else:

        class Flat(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.head = nn.Linear(3 * 8 * 8, 2)

            def forward(self, x: Any) -> Any:
                return self.head(x.flatten(1))

        model = Flat()
    model.eval()
    torch.save(model.state_dict(), workspace / "checkpoint.pt")


# --- Tabular ------------------------------------------------------------------


def test_permutation_importance_ranks_the_informative_feature(tmp_path: Path) -> None:
    """Cross-checks the subprocess's baseline accuracy against a direct
    in-process forward pass over the same checkpoint: the conversion must
    not have changed the numbers, only where they are computed."""
    import torch

    model = _write_tabular_fixture(tmp_path)

    proc = _run(
        tmp_path,
        {
            "modality": "tabular", "method": "permutation_importance",
            "entrypoint": "model.py:Net", "label_column": "label",
        },
    )
    assert proc.returncode == 0, proc.stderr
    result = _result(tmp_path)

    assert result["method"] == "permutation_importance"
    importances = {f["feature"]: f["importance"] for f in result["features"]}
    assert set(importances) == {"f1", "f2"}
    assert importances["f1"] > importances["f2"]

    import pandas as pd

    frame = pd.read_csv(tmp_path / "data.csv")
    x = torch.tensor(frame[["f1", "f2"]].to_numpy(dtype="float32"))
    y = torch.tensor([0 if v == "a" else 1 for v in frame["label"]], dtype=torch.long)
    with torch.no_grad():
        expected = float((torch.argmax(model(x), dim=-1) == y).float().mean())
    assert result["baseline_accuracy"] == round(expected, 4)
    assert expected >= 0.9  # the fixture really is separable


def test_embedding_projection_tabular_returns_a_labelled_point_per_row(
    tmp_path: Path,
) -> None:
    _write_tabular_fixture(tmp_path)

    proc = _run(
        tmp_path,
        {
            "modality": "tabular", "method": "embedding_projection",
            "entrypoint": "model.py:Net", "label_column": "label",
        },
    )
    assert proc.returncode == 0, proc.stderr
    result = _result(tmp_path)

    assert result["method"] == "embedding_projection"
    assert len(result["points"]) == 60
    assert {p["label"] for p in result["points"]} == {"a", "b"}
    assert all(isinstance(p["x"], float) and isinstance(p["y"], float) for p in result["points"])


# --- Image --------------------------------------------------------------------


def test_grad_cam_produces_a_heatmap_per_sample_image(tmp_path: Path) -> None:
    import base64

    _write_image_fixture(tmp_path)

    proc = _run(
        tmp_path,
        {
            "modality": "image", "method": "grad_cam", "entrypoint": "model.py:Net",
            "input_shape": [3, 8, 8], "classes": ["cat", "dog"],
        },
    )
    assert proc.returncode == 0, proc.stderr
    result = _result(tmp_path)

    assert result["method"] == "grad_cam"
    assert result["layer"] == "Conv2d"
    assert len(result["samples"]) == 4  # 2 classes x 2 images
    assert [s["true_class"] for s in result["samples"]] == ["cat", "cat", "dog", "dog"]
    for sample in result["samples"]:
        assert 0.0 <= sample["confidence"] <= 1.0
        for field in ("original_png", "heatmap_png"):
            prefix = "data:image/png;base64,"
            assert sample[field].startswith(prefix)
            # Real PNG bytes, not just a well-formed-looking string.
            assert base64.b64decode(sample[field][len(prefix):])[:8] == b"\x89PNG\r\n\x1a\n"


def test_grad_cam_pp_produces_a_heatmap_per_sample_image(tmp_path: Path) -> None:
    import base64

    _write_image_fixture(tmp_path)

    proc = _run(
        tmp_path,
        {
            "modality": "image", "method": "grad_cam_pp", "entrypoint": "model.py:Net",
            "input_shape": [3, 8, 8], "classes": ["cat", "dog"],
        },
    )
    assert proc.returncode == 0, proc.stderr
    result = _result(tmp_path)

    assert result["method"] == "grad_cam_pp"
    assert result["layer"] == "Conv2d"  # the same last-conv discovery as Grad-CAM
    assert len(result["samples"]) == 4  # 2 classes x 2 images
    for sample in result["samples"]:
        assert 0.0 <= sample["confidence"] <= 1.0
        prefix = "data:image/png;base64,"
        assert sample["heatmap_png"].startswith(prefix)
        assert base64.b64decode(sample["heatmap_png"][len(prefix):])[:8] == b"\x89PNG\r\n\x1a\n"


def test_grad_cam_pp_is_not_just_grad_cam_under_another_name(tmp_path: Path) -> None:
    """Both run over the same layer and produce the same output shape, so a
    wiring mistake that silently ran plain Grad-CAM would pass every test
    above. The whole reason to add the method is that it weights positions
    *within* a channel, so its heatmap has to differ."""
    _write_image_fixture(tmp_path)
    base = {
        "modality": "image", "entrypoint": "model.py:Net",
        "input_shape": [3, 8, 8], "classes": ["cat", "dog"],
    }

    assert _run(tmp_path, {**base, "method": "grad_cam"}).returncode == 0
    plain = [s["heatmap_png"] for s in _result(tmp_path)["samples"]]

    assert _run(tmp_path, {**base, "method": "grad_cam_pp"}).returncode == 0
    plus_plus = [s["heatmap_png"] for s in _result(tmp_path)["samples"]]

    assert plain != plus_plus


def test_grad_cam_pp_without_a_conv_layer_is_reported_as_a_validation_error(
    tmp_path: Path,
) -> None:
    """Same deliberate-failure shape as Grad-CAM's: exit 0, reported through
    result.json, so worker.py re-raises it as a 422 rather than a crash."""
    _write_image_fixture(tmp_path, MLP_NO_CONV_MODEL)

    proc = _run(
        tmp_path,
        {
            "modality": "image", "method": "grad_cam_pp", "entrypoint": "model.py:Net",
            "input_shape": [3, 8, 8], "classes": ["cat", "dog"],
        },
    )
    assert proc.returncode == 0, proc.stderr
    result = _result(tmp_path)
    assert result["validation_error"] is True
    assert "Conv2d" in result["error"] or "convolution" in result["error"]


def test_grad_cam_pp_matches_the_formula_computed_by_hand(tmp_path: Path) -> None:
    """The one test that checks the mathematics rather than the plumbing.

    captum has no Grad-CAM++ to compare against, and a second copy of the
    same formula would only prove the code equals itself. So this builds a
    model whose activations and gradients are both exactly known, and
    compares against numbers worked out by hand from the paper's closed
    form (alpha = g^2 / (2g^2 + sum(A) * g^3), w = sum(alpha * relu(g)),
    cam = relu(w * A)).

    A 1x1 convolution with weight 2 and no bias over a 2x2 input gives
    A = 2x, and a bias-free linear head makes every dS/dA a weight the test
    chose. One gradient is negative on purpose: its alpha goes negative,
    and relu(g) has to zero its contribution.
    """
    import runpy

    import torch
    import torch.nn as nn

    (tmp_path / "inputs.json").write_text(json.dumps({}), encoding="utf-8")
    (tmp_path / "explain_runner.py").write_text(EXPLAIN_SCRIPT, encoding="utf-8")
    namespace = runpy.run_path(
        str(tmp_path / "explain_runner.py"), run_name="loaded_for_testing"
    )
    grad_cam_pp_heat = namespace["grad_cam_pp_heat"]

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(1, 1, 1, bias=False)
            self.head = nn.Linear(4, 2, bias=False)
            with torch.no_grad():
                self.conv.weight.copy_(torch.tensor([[[[2.0]]]]))
                self.head.weight.copy_(
                    torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.5, -1.0, 2.0, 3.0]])
                )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.conv(x).flatten(1))

    model = Net()
    x = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]], requires_grad=True)
    # A = [2, 4, 6, 8]; class 1 scores 33 against class 0's 2, so it is the
    # prediction, and its head row is exactly dS/dA.
    heat = grad_cam_pp_heat(model, x, model.conv, 1, (2, 2))

    # alpha  = [0.25/3, 1/-18, 4/168, 9/558]
    # relu(g)= [0.5, 0, 2, 3]  -> w = 0.5*alpha0 + 2*alpha2 + 3*alpha3
    weight = 0.5 * (0.25 / 3.0) + 2.0 * (4.0 / 168.0) + 3.0 * (9.0 / 558.0)
    expected = [[weight * 2.0, weight * 4.0], [weight * 6.0, weight * 8.0]]
    assert heat.shape == (2, 2)
    for row in range(2):
        for col in range(2):
            assert abs(float(heat[row][col]) - expected[row][col]) < 1e-6, (
                f"at ({row}, {col}): {heat[row][col]} != {expected[row][col]}"
            )


def test_activation_maps_cover_every_conv_layer_by_name(tmp_path: Path) -> None:
    _write_image_fixture(tmp_path)

    proc = _run(
        tmp_path,
        {
            "modality": "image", "method": "activation_maps", "entrypoint": "model.py:Net",
            "input_shape": [3, 8, 8], "classes": ["cat", "dog"],
        },
    )
    assert proc.returncode == 0, proc.stderr
    result = _result(tmp_path)

    assert result["method"] == "activation_maps"
    assert len(result["samples"]) == 2  # one image per class
    for sample in result["samples"]:
        assert [layer["layer"] for layer in sample["layers"]] == ["conv1", "conv2"]


def test_embedding_projection_image_labels_each_point_with_its_class(tmp_path: Path) -> None:
    _write_image_fixture(tmp_path)

    proc = _run(
        tmp_path,
        {
            "modality": "image", "method": "embedding_projection",
            "entrypoint": "model.py:Net", "input_shape": [3, 8, 8],
            "classes": ["cat", "dog"],
        },
    )
    assert proc.returncode == 0, proc.stderr
    result = _result(tmp_path)

    assert [p["label"] for p in result["points"]] == ["cat", "cat", "dog", "dog"]


# --- Failure shapes the worker depends on -------------------------------------


def test_grad_cam_without_a_conv_layer_is_reported_as_a_validation_error(
    tmp_path: Path,
) -> None:
    """The deliberate "this model can't support this method" failure: the
    script exits 0 and reports through result.json, so worker.py can
    re-raise it as the same ValueError text the explanation row recorded
    before this code moved into a subprocess."""
    _write_image_fixture(tmp_path, MLP_NO_CONV_MODEL)

    proc = _run(
        tmp_path,
        {
            "modality": "image", "method": "grad_cam", "entrypoint": "model.py:Net",
            "input_shape": [3, 8, 8], "classes": ["cat", "dog"],
        },
    )
    assert proc.returncode == 0, proc.stderr
    result = _result(tmp_path)

    assert result["validation_error"] is True
    assert result["error"] == "model has no Conv2d layer — Grad-CAM requires a CNN"


def test_a_broken_entrypoint_fails_loudly_with_no_result_file(tmp_path: Path) -> None:
    """The other shape: a real failure in the user's own code exits nonzero
    and writes nothing, so a stale result.json can never be mistaken for a
    fresh one."""
    _write_tabular_fixture(tmp_path)

    proc = _run(
        tmp_path,
        {
            "modality": "tabular", "method": "permutation_importance",
            "entrypoint": "model.py:NoSuchClass", "label_column": "label",
        },
    )
    assert proc.returncode != 0
    assert not (tmp_path / "result.json").exists()
    assert "NoSuchClass" in proc.stderr


# --- The worker's own translation of those two shapes --------------------------


def test_worker_reraises_a_validation_error_with_its_original_message(
    tmp_path: Path,
) -> None:
    """Exercises worker.py's real subprocess seam (resolve_launch +
    child_env + result.json handling), not just the script."""
    import pytest

    from studio_api.explain.worker import _run_explain_script

    _write_image_fixture(tmp_path, MLP_NO_CONV_MODEL)
    with pytest.raises(ValueError, match="model has no Conv2d layer"):
        _run_explain_script(
            tmp_path,
            {
                "modality": "image", "method": "grad_cam", "entrypoint": "model.py:Net",
                "input_shape": [3, 8, 8], "classes": ["cat", "dog"],
            },
        )


def test_worker_turns_a_model_crash_into_a_runtime_error_carrying_stderr(
    tmp_path: Path,
) -> None:
    import pytest

    from studio_api.explain.worker import _run_explain_script

    _write_tabular_fixture(tmp_path)
    with pytest.raises(RuntimeError, match="NoSuchClass"):
        _run_explain_script(
            tmp_path,
            {
                "modality": "tabular", "method": "permutation_importance",
                "entrypoint": "model.py:NoSuchClass", "label_column": "label",
            },
        )


def test_worker_returns_the_parsed_result_on_success(tmp_path: Path) -> None:
    from studio_api.explain.worker import _run_explain_script

    _write_tabular_fixture(tmp_path)
    result = _run_explain_script(
        tmp_path,
        {
            "modality": "tabular", "method": "permutation_importance",
            "entrypoint": "model.py:Net", "label_column": "label",
        },
    )
    assert result["method"] == "permutation_importance"
    assert len(result["features"]) == 2
