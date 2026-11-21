"""FLOP + memory estimates (R4.6, FR-5.5): the server-side counterpart to
apps/web/src/lib/ir-cost.ts. Every expected number below is cross-checked
against the exact hand-worked cases ir-cost.test.ts already uses, so a
drift between the two ports would show up as a test failure here too."""

from studio_ir import ModelIR, build_cost_report, build_shape_report
from studio_ir.schema import LayerNode

# --- Single-node formulas, matching ir-cost.test.ts's hand-worked cases ----


def test_linear_counts_the_bias_add() -> None:
    from studio_ir.cost import _single_node_flops

    with_bias = LayerNode(
        id="fc", type="Linear", params={"in_features": 20, "out_features": 64}, inputs=[]
    )
    assert _single_node_flops(with_bias, (20,), (64,)) == 2624  # 2*20*64 + 64
    no_bias = LayerNode(
        id="fc", type="Linear",
        params={"in_features": 20, "out_features": 64, "bias": False}, inputs=[],
    )
    assert _single_node_flops(no_bias, (20,), (64,)) == 2560  # 2*20*64


def test_conv2d_square_and_rectangular_kernels() -> None:
    from studio_ir.cost import _single_node_flops

    square = LayerNode(
        id="c", type="Conv2d",
        params={"in_channels": 3, "out_channels": 4, "kernel_size": 3, "padding": 1}, inputs=[],
    )
    # 2*(4*3*3*3*8*8) + 4*8*8
    assert _single_node_flops(square, (3, 8, 8), (4, 8, 8)) == 14080

    rect = LayerNode(
        id="c", type="Conv2d",
        params={
            "in_channels": 3, "out_channels": 4,
            "kernel_size": [3, 5], "padding": [1, 2],
        },
        inputs=[],
    )
    # 2*(4*3*3*5*8*8) + 4*8*8
    assert _single_node_flops(rect, (3, 8, 8), (4, 8, 8)) == 23296


def test_pooling_variants() -> None:
    from studio_ir.cost import _single_node_flops

    maxpool = LayerNode(id="p", type="MaxPool2d", params={"kernel_size": 2}, inputs=[])
    assert _single_node_flops(maxpool, (4, 8, 8), (4, 4, 4)) == 192  # (4-1)*64
    avgpool = LayerNode(id="p", type="AvgPool2d", params={"kernel_size": 2}, inputs=[])
    assert _single_node_flops(avgpool, (4, 8, 8), (4, 4, 4)) == 256  # 4*64
    gap = LayerNode(id="p", type="AdaptiveAvgPool2d", params={"output_size": 1}, inputs=[])
    assert _single_node_flops(gap, (4, 8, 8), (4, 1, 1)) == 256  # every input read once


def test_norms_and_activations() -> None:
    from studio_ir.cost import _single_node_flops

    bn = LayerNode(id="bn", type="BatchNorm2d", params={"num_features": 4}, inputs=[])
    assert _single_node_flops(bn, (4, 8, 8), (4, 8, 8)) == 512  # 2*256
    ln = LayerNode(id="ln", type="LayerNorm", params={"normalized_shape": 64}, inputs=[])
    assert _single_node_flops(ln, (10, 64), (10, 64)) == 1280  # 2*640
    relu = LayerNode(id="r", type="ReLU", inputs=[])
    assert _single_node_flops(relu, (4, 8, 8), (4, 8, 8)) == 256
    gelu = LayerNode(id="g", type="GELU", inputs=[])
    assert _single_node_flops(gelu, (4, 8, 8), (4, 8, 8)) == 1024  # 4*256
    softmax = LayerNode(id="s", type="Softmax", inputs=[])
    assert _single_node_flops(softmax, (10,), (10,)) == 50  # 5*10


def test_lstm_gru_and_deep_bidirectional() -> None:
    from studio_ir.cost import _single_node_flops

    lstm = LayerNode(id="l", type="LSTM", params={"input_size": 8, "hidden_size": 4}, inputs=[])
    assert _single_node_flops(lstm, (5, 8), (4,)) == 1920  # 5*4*2*4*(8+4)
    gru = LayerNode(id="g", type="GRU", params={"input_size": 6, "hidden_size": 4}, inputs=[])
    assert _single_node_flops(gru, (5, 6), (4,)) == 1200  # 5*3*2*4*(6+4)
    deep = LayerNode(
        id="l2", type="LSTM",
        params={"input_size": 6, "hidden_size": 4, "num_layers": 2, "bidirectional": True},
        inputs=[],
    )
    assert _single_node_flops(deep, (5, 6), (8,)) == 7040


def test_attention_and_transformer_encoder_layer() -> None:
    from studio_ir.cost import _single_node_flops

    mha = LayerNode(
        id="a", type="MultiheadAttention", params={"embed_dim": 16, "num_heads": 2}, inputs=[]
    )
    assert _single_node_flops(mha, (10, 16), (10, 16)) == 26880  # 8*s*e^2 + 4*s^2*e
    enc = LayerNode(
        id="e", type="TransformerEncoderLayer",
        params={"d_model": 16, "nhead": 2, "dim_feedforward": 32}, inputs=[],
    )
    assert _single_node_flops(enc, (10, 16), (10, 16)) == 48000


def test_no_arithmetic_layers_cost_nothing() -> None:
    from studio_ir.cost import _single_node_flops

    for layer_type, params in (
        ("Flatten", {}), ("Dropout", {}), ("Identity", {}),
        ("Embedding", {"num_embeddings": 50, "embedding_dim": 8}),
    ):
        node = LayerNode(id="n", type=layer_type, params=params, inputs=[])
        assert _single_node_flops(node, (4, 8), (32,)) == 0


# --- Composite merge nodes (R4.6) — not covered by the web estimate yet ----


def test_add_counts_one_elementwise_sum_per_extra_branch() -> None:
    from studio_ir.cost import _merge_node_flops

    two_branches = LayerNode(id="m", type="Add", inputs=["a", "b"])
    assert _merge_node_flops(two_branches, [(8, 8, 8), (8, 8, 8)], (8, 8, 8)) == 512
    three_branches = LayerNode(id="m", type="Add", inputs=["a", "b", "c"])
    assert _merge_node_flops(three_branches, [(8,), (8,), (8,)], (8,)) == 16  # 2 sums * 8


def test_concat_does_no_arithmetic() -> None:
    from studio_ir.cost import _merge_node_flops

    node = LayerNode(id="m", type="Concat", params={"dim": 0}, inputs=["a", "b"])
    assert _merge_node_flops(node, [(3, 8, 8), (5, 8, 8)], (8, 8, 8)) == 0


# --- Full pipeline ------------------------------------------------------------


def _res_block_ir() -> ModelIR:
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
                id="pool", type="AdaptiveAvgPool2d", params={"output_size": 1}, inputs=["act"]
            ),
            LayerNode(id="flat", type="Flatten", inputs=["pool"]),
            LayerNode(
                id="head", type="Linear",
                params={"in_features": 8, "out_features": 3}, inputs=["flat"],
            ),
        ],
        output="head",
    )


def test_build_cost_report_on_a_residual_block() -> None:
    ir = _res_block_ir()
    shape_report = build_shape_report(ir)
    cost = build_cost_report(ir, shape_report, batch=16, optimizer="adam")

    by_id = {n.id: n.flops for n in cost.per_node}
    assert by_id["stem"] == 37376  # 2*(8*4*3*3*8*8) + 8*8*8
    assert by_id["branch_conv"] == 74240  # 2*(8*8*3*3*8*8) + 8*8*8
    assert by_id["merge"] == 512  # one Add over an (8,8,8) output
    assert by_id["flat"] == 0

    assert cost.flops_per_sample == sum(by_id.values())
    assert cost.train_flops_per_sample == cost.flops_per_sample * 3
    assert cost.param_bytes == shape_report.total_params * 4  # float32
    assert cost.batch == 16


def test_build_cost_report_without_a_precomputed_shape_report() -> None:
    """Passing no shape_report at all infers one internally, matching the
    convenience the web's estimateCost doesn't need (it's always handed an
    already-rendered ShapeResult) but a bare server-side caller might want."""
    ir = _res_block_ir()
    with_report = build_cost_report(ir, build_shape_report(ir))
    without_report = build_cost_report(ir)
    assert with_report == without_report


def test_sgd_uses_fewer_optimizer_copies_than_adam() -> None:
    ir = ModelIR(
        input_shape=[4],
        nodes=[
            LayerNode(
                id="fc", type="Linear", params={"in_features": 4, "out_features": 2}, inputs=[]
            )
        ],
        output="fc",
    )
    adam = build_cost_report(ir, batch=10, optimizer="adam")
    sgd = build_cost_report(ir, batch=10, optimizer="sgd")
    # weights + grads + 2 moments (adam) vs weights + grads + momentum (sgd):
    # same activation bytes either way, strictly fewer training bytes for sgd.
    assert adam.activation_bytes == sgd.activation_bytes
    assert sgd.training_bytes < adam.training_bytes
    assert adam.param_bytes == sgd.param_bytes


def test_batch_size_is_clamped_to_at_least_one() -> None:
    ir = ModelIR(
        input_shape=[4],
        nodes=[
            LayerNode(
                id="fc", type="Linear", params={"in_features": 4, "out_features": 2}, inputs=[]
            )
        ],
        output="fc",
    )
    for batch in (0, -5):
        assert build_cost_report(ir, batch=batch).batch == 1
