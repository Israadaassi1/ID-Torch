"""IR package tests: validation, shape inference, param counts, round-trip."""

import pytest

from studio_ir import (
    IrValidationError,
    LayerNode,
    ModelIR,
    ShapeError,
    build_shape_report,
    parse_model_code,
    render_model_code,
)


def small_cnn() -> ModelIR:
    """3x32x32 → conv(16) → relu → pool → flatten → linear(10)."""
    return ModelIR(
        name="SmallCnn",
        input_shape=[3, 32, 32],
        nodes=[
            LayerNode(
                id="conv1",
                type="Conv2d",
                params={"in_channels": 3, "out_channels": 16, "kernel_size": 3, "padding": 1},
                inputs=[],
            ),
            LayerNode(id="act1", type="ReLU", inputs=["conv1"]),
            LayerNode(id="pool1", type="MaxPool2d", params={"kernel_size": 2}, inputs=["act1"]),
            LayerNode(id="flat", type="Flatten", inputs=["pool1"]),
            LayerNode(
                id="head",
                type="Linear",
                params={"in_features": 16 * 16 * 16, "out_features": 10},
                inputs=["flat"],
            ),
        ],
        output="head",
    )


# --- Shape inference + parameter counting -----------------------------------


def test_shape_report_matches_hand_computation() -> None:
    report = build_shape_report(small_cnn())
    by_id = {n.id: n for n in report.nodes}

    assert by_id["conv1"].output_shape == [16, 32, 32]  # padding=1 keeps size
    assert by_id["pool1"].output_shape == [16, 16, 16]
    assert by_id["flat"].output_shape == [4096]
    assert report.output_shape == [10]

    # Conv: 16*(3*3*3)+16 = 448; Linear: 4096*10+10 = 40970; the rest are 0.
    assert by_id["conv1"].param_count == 448
    assert by_id["head"].param_count == 40970
    assert report.total_params == 448 + 40970


def test_total_params_sum() -> None:
    report = build_shape_report(small_cnn())
    assert report.total_params == sum(n.param_count for n in report.nodes)


def test_linear_after_conv_needs_flatten() -> None:
    ir = ModelIR(
        input_shape=[3, 8, 8],
        nodes=[
            LayerNode(
                id="conv1",
                type="Conv2d",
                params={"in_channels": 3, "out_channels": 4, "kernel_size": 3},
                inputs=[],
            ),
            LayerNode(
                id="head",
                type="Linear",
                params={"in_features": 144, "out_features": 2},
                inputs=["conv1"],
            ),
        ],
        output="head",
    )
    with pytest.raises(ShapeError, match="Add a Flatten layer"):
        build_shape_report(ir)


def test_channel_mismatch_is_explained() -> None:
    ir = ModelIR(
        input_shape=[3, 8, 8],
        nodes=[
            LayerNode(
                id="conv1",
                type="Conv2d",
                params={"in_channels": 8, "out_channels": 4, "kernel_size": 3},
                inputs=[],
            ),
        ],
        output="conv1",
    )
    with pytest.raises(ShapeError, match="in_channels=8 but the incoming tensor has 3"):
        build_shape_report(ir)


def test_kernel_too_large_collapses() -> None:
    ir = ModelIR(
        input_shape=[1, 4, 4],
        nodes=[
            LayerNode(
                id="conv1",
                type="Conv2d",
                params={"in_channels": 1, "out_channels": 1, "kernel_size": 7},
                inputs=[],
            ),
        ],
        output="conv1",
    )
    with pytest.raises(ShapeError, match="too small"):
        build_shape_report(ir)


# --- Structural validation ---------------------------------------------------


def test_unknown_layer_rejected() -> None:
    ir = ModelIR(
        input_shape=[4],
        nodes=[LayerNode(id="x1", type="Quantum", inputs=[])],
        output="x1",
    )
    with pytest.raises(IrValidationError, match="Unsupported layer type"):
        ir.validate_structure()


def test_missing_required_param_rejected() -> None:
    ir = ModelIR(
        input_shape=[4],
        nodes=[LayerNode(id="fc", type="Linear", params={"in_features": 4}, inputs=[])],
        output="fc",
    )
    with pytest.raises(IrValidationError, match="missing required"):
        ir.validate_structure()


def test_non_sequential_inputs_rejected() -> None:
    ir = ModelIR(
        input_shape=[4],
        nodes=[
            LayerNode(
                id="a", type="Linear", params={"in_features": 4, "out_features": 4}, inputs=[]
            ),
            LayerNode(
                id="b",
                type="Linear",
                params={"in_features": 4, "out_features": 2},
                inputs=["nope"],
            ),
        ],
        output="b",
    )
    with pytest.raises(IrValidationError, match="must take input from"):
        ir.validate_structure()


# --- Code round-trip (FR-5.4) -------------------------------------------------


def test_render_parse_round_trip() -> None:
    ir = small_cnn()
    code = render_model_code(ir)
    assert "class SmallCnn(nn.Module):" in code
    assert "self.conv1 = nn.Conv2d(in_channels=3, out_channels=16" in code

    parsed = parse_model_code(code)
    assert parsed is not None
    assert parsed.model_dump() == ir.model_dump()


def test_render_is_deterministic() -> None:
    assert render_model_code(small_cnn()) == render_model_code(small_cnn())


def test_parse_handwritten_positional_args() -> None:
    code = """
import torch
from torch import nn

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(20, 64)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(64, 3)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x
"""
    ir = parse_model_code(code, input_shape=[20])
    assert ir is not None
    assert [n.type for n in ir.nodes] == ["Linear", "ReLU", "Linear"]
    assert ir.nodes[0].params == {"in_features": 20, "out_features": 64}
    report = build_shape_report(ir)
    assert report.output_shape == [3]


# --- Sequence layers: LSTM/GRU/MultiheadAttention/TransformerEncoderLayer ----


def _embedding(dim: int) -> LayerNode:
    return LayerNode(
        id="emb", type="Embedding", params={"num_embeddings": 50, "embedding_dim": dim}
    )


def _rnn_ir(rnn_layer: LayerNode, hidden_out: int) -> ModelIR:
    """An Embedding feeding an LSTM/GRU node, whose input_size must match
    the embedding_dim."""
    return ModelIR(
        name="TextClf",
        input_shape=[10],
        nodes=[
            LayerNode(
                id="emb", type="Embedding",
                params={"num_embeddings": 50, "embedding_dim": rnn_layer.params["input_size"]},
                inputs=[],
            ),
            rnn_layer,
            LayerNode(
                id="head", type="Linear",
                params={"in_features": hidden_out, "out_features": 3},
                inputs=[rnn_layer.id],
            ),
        ],
        output="head",
    )


def test_lstm_shape_is_final_hidden_state() -> None:
    lstm = LayerNode(
        id="rnn", type="LSTM",
        params={"input_size": 8, "hidden_size": 16}, inputs=["emb"],
    )
    report = build_shape_report(_rnn_ir(lstm, hidden_out=16))
    by_id = {n.id: n for n in report.nodes}
    assert by_id["rnn"].output_shape == [16]
    # 1 layer, 1 direction: 4 gates * hidden * (input + hidden + 2)
    assert by_id["rnn"].param_count == 4 * 16 * (8 + 16 + 2)


def test_lstm_bidirectional_doubles_hidden_output() -> None:
    lstm = LayerNode(
        id="rnn", type="LSTM",
        params={"input_size": 8, "hidden_size": 16, "bidirectional": True}, inputs=["emb"],
    )
    report = build_shape_report(_rnn_ir(lstm, hidden_out=32))
    by_id = {n.id: n for n in report.nodes}
    assert by_id["rnn"].output_shape == [32]  # 16 * 2 directions


def test_gru_shape_and_params() -> None:
    gru = LayerNode(
        id="rnn", type="GRU",
        params={"input_size": 8, "hidden_size": 12}, inputs=["emb"],
    )
    report = build_shape_report(_rnn_ir(gru, hidden_out=12))
    by_id = {n.id: n for n in report.nodes}
    assert by_id["rnn"].output_shape == [12]
    assert by_id["rnn"].param_count == 3 * 12 * (8 + 12 + 2)  # 3 gates for GRU


def test_multihead_attention_preserves_shape() -> None:
    ir = ModelIR(
        input_shape=[10],
        nodes=[
            _embedding(8),
            LayerNode(
                id="mha", type="MultiheadAttention",
                params={"embed_dim": 8, "num_heads": 2}, inputs=["emb"],
            ),
        ],
        output="mha",
    )
    report = build_shape_report(ir)
    assert report.output_shape == [10, 8]  # (seq_len, embed_dim) unchanged


def test_multihead_attention_rejects_indivisible_heads() -> None:
    ir = ModelIR(
        input_shape=[10],
        nodes=[
            _embedding(7),
            LayerNode(
                id="mha", type="MultiheadAttention",
                params={"embed_dim": 7, "num_heads": 2}, inputs=["emb"],
            ),
        ],
        output="mha",
    )
    with pytest.raises(ShapeError, match="must be divisible by"):
        build_shape_report(ir)


def test_transformer_encoder_layer_preserves_shape() -> None:
    ir = ModelIR(
        input_shape=[10],
        nodes=[
            _embedding(8),
            LayerNode(
                id="enc", type="TransformerEncoderLayer",
                params={"d_model": 8, "nhead": 2, "dim_feedforward": 16}, inputs=["emb"],
            ),
        ],
        output="enc",
    )
    report = build_shape_report(ir)
    assert report.output_shape == [10, 8]
    assert report.nodes[-1].param_count > 0


def test_lstm_forward_uses_final_hidden_state_and_batch_first() -> None:
    lstm = LayerNode(
        id="rnn", type="LSTM", params={"input_size": 8, "hidden_size": 16}, inputs=["emb"],
    )
    code = render_model_code(_rnn_ir(lstm, hidden_out=16))
    assert "nn.LSTM(input_size=8, hidden_size=16, batch_first=True)" in code
    assert "_, (h_n, _c_n) = self.rnn(x)" in code
    assert "x = h_n[-1]" in code


def test_multihead_attention_forward_uses_self_attention_and_discards_weights() -> None:
    ir = ModelIR(
        input_shape=[10],
        nodes=[
            _embedding(8),
            LayerNode(
                id="mha", type="MultiheadAttention",
                params={"embed_dim": 8, "num_heads": 2}, inputs=["emb"],
            ),
        ],
        output="mha",
    )
    code = render_model_code(ir)
    assert "x, _ = self.mha(x, x, x)" in code


def test_transformer_encoder_layer_round_trips() -> None:
    """Unlike LSTM/GRU/MHA, TransformerEncoderLayer's forward is a plain
    single-line call — it fits the generic x = self.<id>(x) pattern, so it
    round-trips through parse_model_code like any other layer."""
    ir = ModelIR(
        name="Enc",
        input_shape=[10],
        nodes=[
            _embedding(8),
            LayerNode(
                id="enc", type="TransformerEncoderLayer",
                params={"d_model": 8, "nhead": 2}, inputs=["emb"],
            ),
        ],
        output="enc",
    )
    code = render_model_code(ir)
    parsed = parse_model_code(code)
    assert parsed is not None
    assert parsed.model_dump() == ir.model_dump()


def test_lstm_forward_is_opaque_on_reparse() -> None:
    """LSTM's tuple-unpacking forward doesn't match the sequential x = self.
    <id>(x) pattern the extractor recognizes — it becomes custom/opaque code
    rather than round-tripping, which is the documented, safe fallback."""
    lstm = LayerNode(
        id="rnn", type="LSTM", params={"input_size": 8, "hidden_size": 16}, inputs=["emb"],
    )
    code = render_model_code(_rnn_ir(lstm, hidden_out=16))
    assert parse_model_code(code) is None


# --- New layer types (R4.6): Conv1d, ConvTranspose2d, GroupNorm, Upsample, Identity --


def test_conv1d_shape_and_params() -> None:
    ir = ModelIR(
        input_shape=[3, 10],
        nodes=[
            LayerNode(
                id="conv1", type="Conv1d",
                params={"in_channels": 3, "out_channels": 4, "kernel_size": 3}, inputs=[],
            ),
        ],
        output="conv1",
    )
    report = build_shape_report(ir)
    assert report.output_shape == [4, 8]  # (10 - 3) // 1 + 1 = 8
    assert report.nodes[0].param_count == 4 * (3 * 3) + 4  # weights + bias


def test_conv1d_channel_mismatch_is_explained() -> None:
    ir = ModelIR(
        input_shape=[3, 10],
        nodes=[
            LayerNode(
                id="conv1", type="Conv1d",
                params={"in_channels": 8, "out_channels": 4, "kernel_size": 3}, inputs=[],
            ),
        ],
        output="conv1",
    )
    with pytest.raises(ShapeError, match="in_channels=8 but the incoming tensor has 3"):
        build_shape_report(ir)


def test_conv_transpose_2d_upsamples_spatial_size() -> None:
    ir = ModelIR(
        input_shape=[4, 8, 8],
        nodes=[
            LayerNode(
                id="deconv", type="ConvTranspose2d",
                params={
                    "in_channels": 4, "out_channels": 3, "kernel_size": 3,
                    "stride": 2, "padding": 1, "output_padding": 1,
                },
                inputs=[],
            ),
        ],
        output="deconv",
    )
    report = build_shape_report(ir)
    assert report.output_shape == [3, 16, 16]
    # weight is (in_channels, out_channels, kH, kW), plus bias.
    assert report.nodes[0].param_count == 4 * 3 * 3 * 3 + 3


def test_group_norm_preserves_shape_and_counts_affine_params() -> None:
    ir = ModelIR(
        input_shape=[8, 4, 4],
        nodes=[
            LayerNode(
                id="gn", type="GroupNorm",
                params={"num_groups": 4, "num_channels": 8}, inputs=[],
            ),
        ],
        output="gn",
    )
    report = build_shape_report(ir)
    assert report.output_shape == [8, 4, 4]
    assert report.nodes[0].param_count == 16  # 2 * num_channels, affine defaults True


def test_group_norm_rejects_indivisible_groups() -> None:
    ir = ModelIR(
        input_shape=[8, 4, 4],
        nodes=[
            LayerNode(
                id="gn", type="GroupNorm",
                params={"num_groups": 3, "num_channels": 8}, inputs=[],
            ),
        ],
        output="gn",
    )
    with pytest.raises(ShapeError, match="must be divisible by"):
        build_shape_report(ir)


def test_upsample_scales_spatial_size_with_zero_params() -> None:
    ir = ModelIR(
        input_shape=[3, 4, 4],
        nodes=[
            LayerNode(id="up", type="Upsample", params={"scale_factor": 2}, inputs=[]),
        ],
        output="up",
    )
    report = build_shape_report(ir)
    assert report.output_shape == [3, 8, 8]
    assert report.nodes[0].param_count == 0


def test_identity_passes_shape_through_unchanged() -> None:
    ir = ModelIR(
        input_shape=[3, 4, 4],
        nodes=[LayerNode(id="id1", type="Identity", inputs=[])],
        output="id1",
    )
    report = build_shape_report(ir)
    assert report.output_shape == [3, 4, 4]
    assert report.nodes[0].param_count == 0


def test_new_layer_types_render_and_round_trip() -> None:
    ir = ModelIR(
        name="NewLayers",
        input_shape=[4, 8, 8],
        nodes=[
            LayerNode(
                id="deconv", type="ConvTranspose2d",
                params={
                    "in_channels": 4, "out_channels": 3, "kernel_size": 3,
                    "stride": 2, "padding": 1, "output_padding": 1,
                },
                inputs=[],
            ),
            LayerNode(
                id="gn", type="GroupNorm",
                params={"num_groups": 1, "num_channels": 3}, inputs=["deconv"],
            ),
            LayerNode(id="up", type="Upsample", params={"scale_factor": 2}, inputs=["gn"]),
            LayerNode(id="id1", type="Identity", inputs=["up"]),
        ],
        output="id1",
    )
    code = render_model_code(ir)
    assert "self.deconv = nn.ConvTranspose2d(in_channels=4, out_channels=3" in code
    assert "self.gn = nn.GroupNorm(num_groups=1, num_channels=3)" in code
    assert "self.up = nn.Upsample(scale_factor=2)" in code
    assert "self.id1 = nn.Identity()" in code

    parsed = parse_model_code(code)
    assert parsed is not None
    assert parsed.model_dump() == ir.model_dump()


# --- Composite Sequential/Residual/Concat blocks (R4.6) --------------------


def _res_block_ir() -> ModelIR:
    """stem(conv) -> branch_conv -> Add(branch_conv, stem) -> relu -> ... :
    a classic ResNet-style residual block, where `stem`'s output is both
    the branch's input and the identity shortcut merged back in."""
    return ModelIR(
        name="ResBlock",
        input_shape=[4, 8, 8],
        nodes=[
            LayerNode(
                id="stem", type="Conv2d",
                params={"in_channels": 4, "out_channels": 8, "kernel_size": 3, "padding": 1},
                inputs=[],
            ),
            LayerNode(
                id="branch_conv", type="Conv2d",
                params={"in_channels": 8, "out_channels": 8, "kernel_size": 3, "padding": 1},
                inputs=["stem"],
            ),
            LayerNode(id="merge", type="Add", inputs=["branch_conv", "stem"]),
            LayerNode(id="act", type="ReLU", inputs=["merge"]),
            LayerNode(
                id="pool", type="AdaptiveAvgPool2d",
                params={"output_size": 1}, inputs=["act"],
            ),
            LayerNode(id="flat", type="Flatten", inputs=["pool"]),
            LayerNode(
                id="head", type="Linear",
                params={"in_features": 8, "out_features": 3}, inputs=["flat"],
            ),
        ],
        output="head",
    )


def test_residual_add_block_shape_and_params() -> None:
    report = build_shape_report(_res_block_ir())
    by_id = {n.id: n for n in report.nodes}
    assert by_id["stem"].output_shape == [8, 8, 8]
    assert by_id["branch_conv"].output_shape == [8, 8, 8]
    assert by_id["merge"].output_shape == [8, 8, 8]  # Add preserves shape
    assert by_id["merge"].param_count == 0
    assert report.output_shape == [3]
    # stem: 8*(4*3*3)+8=296; branch_conv: 8*(8*3*3)+8=584; head: 8*3+3=27.
    assert report.total_params == 296 + 584 + 27


def test_add_rejects_mismatched_branch_shapes() -> None:
    ir = ModelIR(
        input_shape=[4, 8, 8],
        nodes=[
            LayerNode(
                id="a", type="Conv2d",
                params={"in_channels": 4, "out_channels": 8, "kernel_size": 3, "padding": 1},
                inputs=[],
            ),
            LayerNode(
                id="b", type="Conv2d",
                params={"in_channels": 4, "out_channels": 5, "kernel_size": 3, "padding": 1},
                inputs=[],
            ),
            LayerNode(id="merge", type="Add", inputs=["a", "b"]),
        ],
        output="merge",
    )
    with pytest.raises(ShapeError, match="Add needs identical shapes"):
        build_shape_report(ir)


def _concat_block_ir(dim: int = 0) -> ModelIR:
    """Two parallel branches, both reading the model's raw input directly
    (neither is "the first node"), merged by a channel-wise Concat."""
    return ModelIR(
        name="ConcatBlock",
        input_shape=[4, 8, 8],
        nodes=[
            LayerNode(
                id="branch_a", type="Conv2d",
                params={"in_channels": 4, "out_channels": 3, "kernel_size": 3, "padding": 1},
                inputs=[],
            ),
            LayerNode(
                id="branch_b", type="Conv2d",
                params={"in_channels": 4, "out_channels": 5, "kernel_size": 3, "padding": 1},
                inputs=[],
            ),
            LayerNode(
                id="merge", type="Concat",
                params={"dim": dim}, inputs=["branch_a", "branch_b"],
            ),
        ],
        output="merge",
    )


def test_concat_block_sums_the_channel_axis() -> None:
    report = build_shape_report(_concat_block_ir(dim=0))
    assert report.output_shape == [8, 8, 8]  # 3 + 5 channels, H/W unchanged
    assert report.nodes[-1].param_count == 0


def test_concat_rejects_mismatched_non_concat_axes() -> None:
    ir = ModelIR(
        input_shape=[4, 8, 8],
        nodes=[
            LayerNode(
                id="a", type="Conv2d",
                params={"in_channels": 4, "out_channels": 3, "kernel_size": 3}, inputs=[],
            ),
            LayerNode(
                id="b", type="Conv2d",
                params={"in_channels": 4, "out_channels": 3, "kernel_size": 3, "padding": 1},
                inputs=[],
            ),
            LayerNode(id="merge", type="Concat", params={"dim": 0}, inputs=["a", "b"]),
        ],
        output="merge",
    )
    with pytest.raises(ShapeError, match="must match on every axis except"):
        build_shape_report(ir)


def test_concat_rejects_out_of_range_dim() -> None:
    ir = _concat_block_ir(dim=5)
    with pytest.raises(ShapeError, match="out of range"):
        build_shape_report(ir)


def _linear(id_: str, inputs: list[str], out_features: int = 4) -> LayerNode:
    return LayerNode(
        id=id_, type="Linear",
        params={"in_features": 4, "out_features": out_features}, inputs=inputs,
    )


def test_merge_node_needs_at_least_two_inputs() -> None:
    ir = ModelIR(
        input_shape=[4],
        nodes=[_linear("a", []), LayerNode(id="merge", type="Add", inputs=["a"])],
        output="merge",
    )
    with pytest.raises(IrValidationError, match="needs at least 2 inputs"):
        ir.validate_structure()


def test_merge_node_rejects_an_undeclared_branch() -> None:
    """A merge node can't read the raw model input directly — it has to
    go through an explicit Identity(inputs=[]) node, same as the one named
    in the error, so every merge input is an already-shaped, named branch."""
    ir = ModelIR(
        input_shape=[4],
        nodes=[_linear("a", []), LayerNode(id="merge", type="Add", inputs=["a", "nope"])],
        output="merge",
    )
    with pytest.raises(IrValidationError, match="are not declared before it"):
        ir.validate_structure()


def test_unused_branch_is_rejected_as_a_dead_end() -> None:
    ir = ModelIR(
        input_shape=[4],
        nodes=[
            _linear("a", []),
            LayerNode(id="dead", type="ReLU", inputs=["a"]),  # never consumed, not the output
            _linear("head", ["a"], out_features=2),
        ],
        output="head",
    )
    with pytest.raises(IrValidationError, match="is never used by a later node"):
        ir.validate_structure()


def test_two_branches_may_both_read_the_raw_model_input() -> None:
    """Generalizes beyond "only the first node may have empty inputs":
    any number of sibling branches may each start from the model input,
    as long as they're eventually merged back (or one is the output)."""
    ir = _concat_block_ir()
    ir.validate_structure()  # does not raise


def test_residual_and_concat_blocks_render_as_named_variables_and_stay_opaque() -> None:
    """Branching/merge graphs can't use the single-`x`-reused forward() a
    purely sequential graph gets — render_model_code switches to a named
    variable per node (v_<id>) instead. parse_model_code doesn't recognize
    that pattern yet (documented in codegen.py), so it round-trips to None
    — the same safe "custom code" fallback LSTM/MHA already rely on."""
    code = render_model_code(_res_block_ir())
    assert "v_stem = self.stem(x)" in code
    assert "v_merge = v_branch_conv + v_stem" in code
    assert "return v_head" in code
    assert parse_model_code(code) is None

    concat_code = render_model_code(_concat_block_ir(dim=0))
    assert "v_branch_a = self.branch_a(x)" in concat_code
    assert "v_branch_b = self.branch_b(x)" in concat_code
    # dim 0 (batchless) becomes dim=1 once the batch dimension is accounted for.
    assert "v_merge = torch.cat([v_branch_a, v_branch_b], dim=1)" in concat_code
    assert parse_model_code(concat_code) is None


def test_parse_custom_code_returns_none_not_error() -> None:
    custom = """
import torch
from torch import nn

class Fancy(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(4, 4) for _ in range(3)])

    def forward(self, x):
        for block in self.blocks:
            x = block(x) + x
        return x
"""
    assert parse_model_code(custom) is None
    assert parse_model_code("this is not python !!!") is None
    assert parse_model_code("x = 1\n") is None


# --- Dense (per-pixel) encoder/decoder graphs (R4.8) -------------------------


def _dense_encoder_decoder(size: int = 32, num_classes: int = 3) -> ModelIR:
    """The shape a segmentation template needs: downsample twice, upsample
    back with kernel_size=stride=2 transposed convs, then a 1x1 conv head —
    so the output grid is the input grid, one logit per class per pixel."""
    return ModelIR(
        name="DenseFcn",
        input_shape=[3, size, size],
        nodes=[
            LayerNode(
                id="enc1", type="Conv2d",
                params={"in_channels": 3, "out_channels": 8, "kernel_size": 3, "padding": 1},
                inputs=[],
            ),
            LayerNode(id="pool1", type="MaxPool2d", params={"kernel_size": 2},
                      inputs=["enc1"]),
            LayerNode(
                id="enc2", type="Conv2d",
                params={"in_channels": 8, "out_channels": 16, "kernel_size": 3, "padding": 1},
                inputs=["pool1"],
            ),
            LayerNode(id="pool2", type="MaxPool2d", params={"kernel_size": 2},
                      inputs=["enc2"]),
            LayerNode(
                id="up1", type="ConvTranspose2d",
                params={"in_channels": 16, "out_channels": 8, "kernel_size": 2, "stride": 2},
                inputs=["pool2"],
            ),
            LayerNode(
                id="up2", type="ConvTranspose2d",
                params={"in_channels": 8, "out_channels": 8, "kernel_size": 2, "stride": 2},
                inputs=["up1"],
            ),
            LayerNode(
                id="head", type="Conv2d",
                params={"in_channels": 8, "out_channels": num_classes, "kernel_size": 1},
                inputs=["up2"],
            ),
        ],
        output="head",
    )


def test_dense_encoder_decoder_restores_the_input_resolution() -> None:
    report = build_shape_report(_dense_encoder_decoder(size=32, num_classes=3))
    by_id = {n.id: n for n in report.nodes}

    assert by_id["pool2"].output_shape == [16, 8, 8]
    assert by_id["up1"].output_shape == [8, 16, 16]
    assert by_id["up2"].output_shape == [8, 32, 32]
    assert report.output_shape == [3, 32, 32]  # dense logits, not a label
    # 1x1 head: 3*(8*1*1) weights + 3 biases.
    assert by_id["head"].param_count == 3 * 8 + 3


def test_dense_encoder_decoder_round_trips() -> None:
    """Deliberately skip-free: a Concat skip would make the forward() a
    named-variable DAG, which parse_model_code reads back as None."""
    ir = _dense_encoder_decoder()
    code = render_model_code(ir)
    assert "self.up1 = nn.ConvTranspose2d(in_channels=16, out_channels=8" in code
    assert "self.head = nn.Conv2d(in_channels=8, out_channels=3, kernel_size=1)" in code

    parsed = parse_model_code(code)
    assert parsed is not None
    assert parsed.model_dump() == ir.model_dump()
