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
