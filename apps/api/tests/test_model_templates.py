"""Template gallery (FR-5.6) at the IR level, with no database: every
template must produce a valid IR, a shape report that matches what the
rendered code really does, and code that parses back into the same IR
(templates.py's round-trip-safe-by-construction promise).

The torch checks here execute the *rendered* source — the only thing that
proves the IR's predicted output shape and parameter count agree with the
module the generated code actually builds.
"""

import re
from pathlib import Path
from typing import Any

import pytest
import torch
from studio_ir import ModelIR, build_shape_report, parse_model_code, render_model_code

from studio_api.errors import ApiError
from studio_api.mlmodels.templates import (
    TEMPLATES,
    audio_classification_cnn,
    build_template,
    segmentation_fcn,
    tabular_regression_mlp,
)
from studio_api.models import ModelTask


def _instantiate(ir: ModelIR) -> torch.nn.Module:
    """Render the IR and exec the result, returning the live module."""
    namespace: dict[str, Any] = {}
    exec(compile(render_model_code(ir), f"<{ir.name}>", "exec"), namespace)
    module = namespace[ir.name]()
    assert isinstance(module, torch.nn.Module)
    return module


def _assert_round_trips(ir: ModelIR) -> None:
    parsed = parse_model_code(render_model_code(ir))
    assert parsed is not None, "rendered code no longer parses back into IR"
    assert parsed.model_dump() == ir.model_dump()


def _assert_matches_torch(ir: ModelIR, batch: int = 4) -> None:
    """Run the generated module for real and hold it to the shape report."""
    report = build_shape_report(ir)
    module = _instantiate(ir).eval()
    with torch.no_grad():
        out = module(torch.zeros(batch, *ir.input_shape))
    assert list(out.shape) == [batch, *report.output_shape]
    assert sum(p.numel() for p in module.parameters()) == report.total_params


def test_every_registered_template_builds() -> None:
    for name in TEMPLATES:
        build_template(name, ModelTask.custom, None).validate_structure()


def test_unknown_template_lists_the_registered_ones() -> None:
    with pytest.raises(ApiError) as exc:
        build_template("no_such_template", ModelTask.custom, None)
    assert exc.value.details == {"available": TEMPLATES}


# --- tabular_regression_mlp (R4.8) -------------------------------------------


def test_tabular_regression_head_emits_one_continuous_value() -> None:
    ir = tabular_regression_mlp()
    head = ir.nodes[-1]

    # A regression head: a single unbounded value, and nothing after it —
    # no Softmax/Sigmoid that would turn it into a bounded score.
    assert build_shape_report(ir).output_shape == [1]
    assert head.type == "Linear"
    assert head.params["out_features"] == 1
    assert [n.type for n in ir.nodes if n.type in ("Softmax", "Sigmoid")] == []


def test_tabular_regression_supports_multi_target() -> None:
    ir = tabular_regression_mlp(num_features=7, num_targets=3)
    assert ir.input_shape == [7]
    assert build_shape_report(ir).output_shape == [3]


def test_tabular_regression_is_reachable_through_build_template() -> None:
    ir = build_template(
        "tabular_regression_mlp",
        ModelTask.tabular_regression,
        {"num_features": 12, "num_targets": 2},
    )
    assert ir.name == "TabularRegressor"
    assert ir.input_shape == [12]
    assert build_shape_report(ir).output_shape == [2]


def test_tabular_regression_round_trips_and_runs_in_torch() -> None:
    ir = tabular_regression_mlp(num_features=12)
    _assert_round_trips(ir)
    _assert_matches_torch(ir)


def test_tabular_regression_differs_from_the_classification_mlp() -> None:
    """The gap R4.8 closes: a regression task used to borrow tabular_mlp,
    whose 2-logit head does not match the trainer's (N, 1) MSE target."""
    classifier = build_template("tabular_mlp", ModelTask.tabular_classification, None)
    regressor = build_template("tabular_regression_mlp", ModelTask.tabular_regression, None)
    assert build_shape_report(classifier).output_shape == [2]
    assert build_shape_report(regressor).output_shape == [1]
    assert regressor.name != classifier.name


# --- segmentation_fcn (R4.8) -------------------------------------------------


def test_segmentation_output_is_dense_logits_at_input_resolution() -> None:
    ir = segmentation_fcn([3, 64, 64], num_classes=5)
    head = ir.nodes[-1]

    assert build_shape_report(ir).output_shape == [5, 64, 64]
    # Fully convolutional: a 1x1 conv head, never a Flatten/Linear — those
    # would collapse the spatial grid a per-pixel task needs.
    assert head.type == "Conv2d"
    assert head.params["kernel_size"] == 1
    assert [n.type for n in ir.nodes if n.type in ("Flatten", "Linear")] == []


def test_segmentation_rejects_a_size_the_decoder_cannot_restore() -> None:
    with pytest.raises(ApiError, match="divisible by 4"):
        segmentation_fcn([3, 64, 66])
    with pytest.raises(ApiError, match="divisible by 4"):
        build_template("segmentation_fcn", ModelTask.segmentation, {"input_shape": [1, 30, 32]})


def test_segmentation_is_reachable_through_build_template() -> None:
    ir = build_template(
        "segmentation_fcn", ModelTask.segmentation, {"input_shape": [1, 32, 48], "num_classes": 3}
    )
    assert ir.name == "SegmentationFcn"
    assert build_shape_report(ir).output_shape == [3, 32, 48]


def test_segmentation_round_trips_and_runs_in_torch() -> None:
    ir = segmentation_fcn([3, 32, 32], num_classes=3)
    _assert_round_trips(ir)
    _assert_matches_torch(ir, batch=2)


def test_segmentation_stays_purely_sequential() -> None:
    """A merge node (Add/Concat — i.e. U-Net skips) would render a forward()
    parse.py reads back as opaque custom code, breaking the round trip."""
    ir = segmentation_fcn()
    assert all(n.type not in ("Add", "Concat") for n in ir.nodes)
    previous: str | None = None
    for node in ir.nodes:
        assert node.inputs == ([] if previous is None else [previous])
        previous = node.id


# --- Audio (R4.8) -------------------------------------------------------------


@pytest.mark.parametrize(("n_mels", "frames"), [(64, 101), (40, 51), (13, 7), (80, 301)])
def test_audio_cnn_round_trips_and_runs_in_torch(n_mels: int, frames: int) -> None:
    """Odd spectrogram sizes too: floor-division pooling plus the global
    average pool must keep shape inference and real torch in agreement."""
    ir = audio_classification_cnn(n_mels=n_mels, frames=frames, num_classes=5)
    assert ir.input_shape == [1, n_mels, frames]
    _assert_round_trips(ir)
    _assert_matches_torch(ir)
    assert build_shape_report(ir).output_shape == [5]


def test_audio_cnn_head_does_not_depend_on_clip_length() -> None:
    short = audio_classification_cnn(frames=51)
    long = audio_classification_cnn(frames=301)
    assert build_shape_report(short).total_params == build_shape_report(long).total_params


def test_audio_cnn_is_reachable_through_build_template() -> None:
    ir = build_template(
        "audio_classification_cnn",
        ModelTask.audio_classification,
        {"n_mels": 40, "frames": 81, "num_classes": 12},
    )
    assert ir.input_shape == [1, 40, 81]
    assert build_shape_report(ir).output_shape == [12]


# --- Every surface that lists templates agrees with the registry -------------
#
# Both checks below were real drift when written: the web picker offered 3 of
# 5 registered templates and the agent's create_model tool offered 2.

WEB_MODELS_PAGE = (
    Path(__file__).parents[2] / "web" / "src" / "app" / "(app)" / "p" / "[projectId]"
    / "models" / "page.tsx"
)
# A template with no trainer would let a user build a model the Train page
# cannot train (its dataset filter would even pick the wrong modality), so
# the web picker leaves it out on purpose. The agent may still build it.
NOT_IN_WEB_PICKER = {"segmentation_fcn": "no segmentation trainer or mask dataset format yet"}


def test_agent_tool_offers_exactly_the_registered_templates() -> None:
    from studio_api.agent.tools import TEMPLATE_PARAM_HINTS, _registry

    schema = _registry["create_model"].input_schema["properties"]
    assert schema["template"]["enum"] == TEMPLATES
    assert set(TEMPLATE_PARAM_HINTS) == set(TEMPLATES)
    assert set(schema["task"]["enum"]) == {task.value for task in ModelTask}


@pytest.mark.skipif(not WEB_MODELS_PAGE.exists(), reason="web app not checked out alongside")
def test_web_model_picker_offers_every_trainable_template() -> None:
    source = WEB_MODELS_PAGE.read_text(encoding="utf-8")
    block = re.search(r"\nconst TEMPLATES = \{\n(.*?)\n\} satisfies", source, re.DOTALL)
    assert block is not None, "models/page.tsx no longer declares const TEMPLATES"
    offered = set(re.findall(r"^  ([a-z0-9_]+): \{", block.group(1), re.MULTILINE))
    assert offered == set(TEMPLATES) - set(NOT_IN_WEB_PICKER)
