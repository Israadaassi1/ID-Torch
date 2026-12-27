"""The opaque custom-module node (R4.6, FR-5.4).

FR-5.4's exact requirement: "Code that falls outside the IR (custom
modules) MUST still run; the diagram then shows an opaque 'custom module'
node rather than failing." Before this, the parser gave up on the *whole
model* at the first layer it could not express, so a single hand-written
block meant the UI showed no graph at all — the model ran, but there was
no diagram to put an opaque node in.

These tests pin the three halves of the contract: what the parser
degrades (per node, not per model), what it still refuses (a structure it
cannot read), and what codegen and the cost estimate refuse to do with a
lossy IR rather than approximating it.
"""

import pytest

from studio_ir import (
    IrValidationError,
    LayerNode,
    ModelIR,
    build_cost_report,
    build_shape_report,
    parse_model_code,
    render_model_code,
)

CUSTOM_BLOCK_MODEL = '''
import torch
from torch import nn


class Net(nn.Module):
    """Input shape: (3, 32, 32) (batch dimension excluded)."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3)
        self.block = MyBlock(16, dropout=0.1)
        self.flatten = nn.Flatten()

    def forward(self, x):
        x = self.conv(x)
        x = self.block(x)
        x = self.flatten(x)
        return x
'''


def custom_ir() -> ModelIR:
    """A 1-D model whose middle layer is opaque."""
    return ModelIR(
        name="Partly",
        input_shape=[8],
        nodes=[
            LayerNode(id="fc1", type="Linear", params={"in_features": 8, "out_features": 4}),
            LayerNode(id="block", type="Custom", params={"class_name": "MyBlock"},
                      inputs=["fc1"]),
            LayerNode(id="act", type="ReLU", inputs=["block"]),
        ],
        output="act",
    )


class TestParsingDegradesPerNode:
    def test_one_custom_block_no_longer_costs_the_whole_diagram(self) -> None:
        ir = parse_model_code(CUSTOM_BLOCK_MODEL)
        assert ir is not None, "a single custom layer used to make the whole model opaque"
        assert [n.type for n in ir.nodes] == ["Conv2d", "Custom", "Flatten"]
        # The supported layers keep their real parameters.
        assert ir.nodes[0].params["out_channels"] == 16
        assert ir.nodes[2].type == "Flatten"

    def test_the_opaque_node_records_the_name_as_written(self) -> None:
        ir = parse_model_code(CUSTOM_BLOCK_MODEL)
        assert ir is not None
        assert ir.nodes[1].params == {"class_name": "MyBlock"}

    def test_the_opaque_node_keeps_its_place_in_the_chain(self) -> None:
        # The point of drawing it at all: the wiring either side is known.
        ir = parse_model_code(CUSTOM_BLOCK_MODEL)
        assert ir is not None
        assert ir.nodes[1].inputs == ["conv"]
        assert ir.nodes[2].inputs == ["block"]

    def test_constructor_arguments_are_deliberately_not_recorded(self) -> None:
        # `MyBlock(16, dropout=0.1)` — recording half of what the IR cannot
        # express would invite codegen to rebuild the layer wrongly.
        ir = parse_model_code(CUSTOM_BLOCK_MODEL)
        assert ir is not None
        assert list(ir.nodes[1].params) == ["class_name"]

    @pytest.mark.parametrize(
        ("assignment", "expected"),
        [
            ("MyBlock()", "MyBlock"),
            ("nn.Conv3d(3, 4, 3)", "nn.Conv3d"),  # real torch, no IR spec
            ("blocks.Residual(16)", "blocks.Residual"),
            ("torch.nn.Conv3d(3, 4, 3)", "torch.nn.Conv3d"),
        ],
    )
    def test_names_any_plain_dotted_callable(self, assignment: str, expected: str) -> None:
        source = f'''
from torch import nn


class Net(nn.Module):
    """Input shape: (4,) (batch dimension excluded)."""

    def __init__(self) -> None:
        super().__init__()
        self.mid = {assignment}
        self.head = nn.Linear(in_features=4, out_features=2)

    def forward(self, x):
        x = self.mid(x)
        x = self.head(x)
        return x
'''
        ir = parse_model_code(source)
        assert ir is not None
        assert ir.nodes[0].type == "Custom"
        assert ir.nodes[0].params["class_name"] == expected

    def test_a_supported_layer_with_computed_arguments_becomes_opaque(self) -> None:
        # The type is known but its parameters are not, and a Linear node
        # missing in_features/out_features would fail validation outright.
        source = '''
from torch import nn

HIDDEN = 16


class Net(nn.Module):
    """Input shape: (8,) (batch dimension excluded)."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(HIDDEN, 2)

    def forward(self, x):
        x = self.fc(x)
        return x
'''
        ir = parse_model_code(source)
        assert ir is not None
        assert ir.nodes[0].type == "Custom"
        assert ir.nodes[0].params["class_name"] == "nn.Linear"

    def test_a_non_layer_attribute_is_skipped_not_made_opaque(self) -> None:
        # `self.scale = 0.5` is not a layer at all. It used to abort the
        # parse; treating it as opaque would be just as wrong.
        source = '''
from torch import nn


class Net(nn.Module):
    """Input shape: (8,) (batch dimension excluded)."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = 0.5
        self.fc = nn.Linear(in_features=8, out_features=2)

    def forward(self, x):
        x = self.fc(x)
        return x
'''
        ir = parse_model_code(source)
        assert ir is not None
        assert [n.type for n in ir.nodes] == ["Linear"]


class TestParsingStillRefusesUnreadableStructure:
    def test_a_forward_that_is_not_a_plain_chain_is_still_opaque(self) -> None:
        # Nothing to draw: the wiring itself cannot be read, and guessing
        # it would be worse than admitting it.
        source = '''
from torch import nn


class Net(nn.Module):
    """Input shape: (8,) (batch dimension excluded)."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(in_features=8, out_features=2)

    def forward(self, x):
        return self.fc(x) + x
'''
        assert parse_model_code(source) is None

    def test_a_callable_with_no_stable_name_is_refused(self) -> None:
        # `registry["block"](...)` has no name to label a node with.
        source = '''
from torch import nn

registry = {}


class Net(nn.Module):
    """Input shape: (8,) (batch dimension excluded)."""

    def __init__(self) -> None:
        super().__init__()
        self.mid = registry["block"](8)
        self.fc = nn.Linear(in_features=8, out_features=2)

    def forward(self, x):
        x = self.mid(x)
        x = self.fc(x)
        return x
'''
        assert parse_model_code(source) is None

    def test_no_module_class_is_still_opaque(self) -> None:
        assert parse_model_code("x = 1") is None


class TestSchema:
    def test_has_custom_nodes_reports_a_lossy_ir(self) -> None:
        assert custom_ir().has_custom_nodes() is True

    def test_a_fully_supported_ir_is_not_lossy(self) -> None:
        ir = ModelIR(
            name="Plain",
            input_shape=[4],
            nodes=[LayerNode(id="fc", type="Linear",
                             params={"in_features": 4, "out_features": 2})],
            output="fc",
        )
        assert ir.has_custom_nodes() is False

    def test_class_name_is_required(self) -> None:
        ir = ModelIR(
            name="Bad",
            input_shape=[4],
            nodes=[LayerNode(id="block", type="Custom")],
            output="block",
        )
        with pytest.raises(IrValidationError, match="missing required"):
            ir.validate_structure()

    @pytest.mark.parametrize("name", ["not a name", "import os", "a-b", "", "1block", "x" * 200])
    def test_class_name_must_be_a_plain_dotted_path(self, name: str) -> None:
        # Validated rather than trusted: the value is parsed out of user
        # source and then rendered as a diagram label.
        ir = ModelIR(
            name="Bad",
            input_shape=[4],
            nodes=[LayerNode(id="block", type="Custom", params={"class_name": name})],
            output="block",
        )
        with pytest.raises(IrValidationError):
            ir.validate_structure()


class TestCodegenRefuses:
    def test_rendering_a_lossy_ir_is_refused(self) -> None:
        # Generating `self.block = MyBlock()` into a file that does not
        # define MyBlock would replace code that runs with code that
        # cannot import.
        with pytest.raises(IrValidationError, match="cannot be generated"):
            render_model_code(custom_ir())

    def test_the_message_points_at_the_source_instead(self) -> None:
        with pytest.raises(IrValidationError, match="source"):
            render_model_code(custom_ir())


class TestShapeInference:
    def test_an_opaque_node_has_no_shape_and_no_parameter_count(self) -> None:
        report = build_shape_report(custom_ir())
        block = next(n for n in report.nodes if n.id == "block")
        assert block.output_shape is None
        assert block.param_count is None

    def test_unknown_propagates_to_every_later_node(self) -> None:
        # Inference cannot resume after an opaque node: its successor's
        # input is genuinely unknowable, so claiming a shape there would be
        # a fabrication, not an inference.
        report = build_shape_report(custom_ir())
        assert [n.output_shape for n in report.nodes] == [[4], None, None]
        assert report.output_shape is None

    def test_the_report_says_it_is_incomplete(self) -> None:
        assert build_shape_report(custom_ir()).complete is False

    def test_known_layers_before_it_keep_their_real_numbers(self) -> None:
        report = build_shape_report(custom_ir())
        fc1 = next(n for n in report.nodes if n.id == "fc1")
        assert fc1.output_shape == [4]
        assert fc1.param_count == 8 * 4 + 4
        # The total counts what is known and no more, which is exactly why
        # `complete` travels beside it.
        assert report.total_params == 8 * 4 + 4

    def test_a_fully_supported_model_is_unchanged_and_complete(self) -> None:
        ir = ModelIR(
            name="Plain",
            input_shape=[4],
            nodes=[LayerNode(id="fc", type="Linear",
                             params={"in_features": 4, "out_features": 2})],
            output="fc",
        )
        report = build_shape_report(ir)
        assert report.complete is True
        assert report.output_shape == [2]
        assert report.total_params == 4 * 2 + 2

    def test_a_merge_node_with_an_unknown_branch_is_unknown(self) -> None:
        ir = ModelIR(
            name="Merged",
            input_shape=[4],
            nodes=[
                LayerNode(id="stem", type="Identity"),
                LayerNode(id="block", type="Custom", params={"class_name": "MyBlock"},
                          inputs=["stem"]),
                LayerNode(id="merged", type="Add", inputs=["stem", "block"]),
            ],
            output="merged",
        )
        report = build_shape_report(ir)
        # Add would otherwise compare an unknown branch against a known one
        # and raise a shape mismatch, which would read as a user error.
        assert report.nodes[-1].output_shape is None
        assert report.complete is False


class TestCostRefuses:
    def test_a_cost_estimate_is_refused_for_a_lossy_ir(self) -> None:
        # Worse than no estimate: the totals would read as the model's own
        # while silently omitting whatever the opaque block does.
        with pytest.raises(IrValidationError, match="cannot be estimated"):
            build_cost_report(custom_ir())

    def test_a_fully_supported_model_still_costs_normally(self) -> None:
        ir = ModelIR(
            name="Plain",
            input_shape=[4],
            nodes=[LayerNode(id="fc", type="Linear",
                             params={"in_features": 4, "out_features": 2})],
            output="fc",
        )
        report = build_cost_report(ir)
        # This package's established convention (cross-checked against
        # ir-cost.ts's oracle values): a multiply and an add per weight
        # use, plus one add per bias.
        assert report.flops_per_sample == 2 * (4 * 2) + 2
        assert report.param_bytes == (4 * 2 + 2) * 4
