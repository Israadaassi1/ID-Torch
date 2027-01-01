"""FLOP + memory estimates (FR-5.5, R4.6): the server-side counterpart to
apps/web/src/lib/ir-cost.ts's analytic estimates — ported formula-for-
formula so the two never silently disagree, and extended to cover
composite merge nodes (Add/Concat, R4.6), which the web estimate doesn't
yet handle (a separate, already-documented gap there — see docs/11-
remaining-roadmap.md's R4.6 row).

Same philosophy as the web version: a multiply-accumulate counts as 2
FLOPs, cheap element-wise work is included where it is not negligible, and
framework overhead (CUDA context, allocator fragmentation, cuDNN
workspaces) is not. Treat these as "the right order of magnitude" — useful
for comparing architectures and picking a batch size, not a profiler's
measured number.
"""

from typing import Any

from pydantic import BaseModel

from studio_ir.backbones import BACKBONE_LAYER_TYPE, BACKBONES
from studio_ir.schema import (
    INPUT_ROLES,
    MERGE_LAYER_TYPES,
    IrValidationError,
    LayerNode,
    ModelIR,
)
from studio_ir.shapes import Shape, ShapeReport, build_shape_report


def _numel(shape: Shape) -> int:
    total = 1
    for d in shape:
        total *= d
    return total


def _pair(value: Any, fallback: int) -> tuple[int, int]:
    if isinstance(value, list | tuple):
        first = int(value[0])
        return first, int(value[1]) if len(value) > 1 else first
    n = int(value) if isinstance(value, int | float) else fallback
    return n, n


def _num(value: Any, fallback: int) -> int:
    return int(value) if isinstance(value, int | float) else fallback


def _single_node_flops(node: LayerNode, in_shape: Shape, out_shape: Shape) -> int:
    """Forward-pass FLOPs for one sample through one single-input layer —
    a formula-for-formula port of ir-cost.ts's nodeFlops."""
    t, p = node.type, node.params
    out_n = _numel(out_shape)

    if t == "Linear":
        bias = 0 if p.get("bias") is False else _num(p.get("out_features"), 0)
        positions = _numel(out_shape[:-1])  # 1 for a flat input
        return positions * (
            2 * _num(p.get("in_features"), 0) * _num(p.get("out_features"), 0) + bias
        )
    if t == "Conv1d":
        kernel = _num(p.get("kernel_size"), 1)
        macs = (
            _num(p.get("out_channels"), 0)
            * _num(p.get("in_channels"), 0)
            * kernel
            * (out_shape[1] if len(out_shape) > 1 else 1)
        )
        return 2 * macs + (0 if p.get("bias") is False else out_n)
    if t == "Conv2d":
        kh, kw = _pair(p.get("kernel_size"), 1)
        macs = (
            _num(p.get("out_channels"), 0)
            * _num(p.get("in_channels"), 0)
            * kh
            * kw
            * (out_shape[1] if len(out_shape) > 1 else 1)
            * (out_shape[2] if len(out_shape) > 2 else 1)
        )
        return 2 * macs + (0 if p.get("bias") is False else out_n)
    if t == "ConvTranspose2d":
        kh, kw = _pair(p.get("kernel_size"), 1)
        macs = (
            _num(p.get("in_channels"), 0)
            * _num(p.get("out_channels"), 0)
            * kh
            * kw
            * (out_shape[1] if len(out_shape) > 1 else 1)
            * (out_shape[2] if len(out_shape) > 2 else 1)
        )
        return 2 * macs + (0 if p.get("bias") is False else out_n)
    if t in ("BatchNorm1d", "BatchNorm2d", "LayerNorm", "GroupNorm"):
        return 2 * out_n
    if t in ("ReLU", "LeakyReLU"):
        return out_n
    if t in ("GELU", "SiLU", "Sigmoid", "Tanh"):
        return 4 * out_n
    if t == "Softmax":
        return 5 * out_n
    if t == "MaxPool2d":
        kh, kw = _pair(p.get("kernel_size"), 1)
        return (kh * kw - 1) * out_n
    if t == "AvgPool2d":
        kh, kw = _pair(p.get("kernel_size"), 1)
        return kh * kw * out_n
    if t == "AdaptiveAvgPool2d":
        return _numel(in_shape)
    if t == "Upsample":
        return out_n
    if t in ("LSTM", "GRU"):
        seq = in_shape[0] if in_shape else 1
        gates = 4 if t == "LSTM" else 3
        hidden = _num(p.get("hidden_size"), 0)
        num_layers = _num(p.get("num_layers"), 1)
        dirs = 2 if p.get("bidirectional") is True else 1
        total = 0
        layer_input = in_shape[1] if len(in_shape) > 1 else 0
        for _ in range(num_layers):
            total += dirs * seq * gates * 2 * hidden * (layer_input + hidden)
            layer_input = hidden * dirs
        return total
    if t == "MultiheadAttention":
        s = in_shape[0] if in_shape else 1
        e = in_shape[1] if len(in_shape) > 1 else 0
        return 8 * s * e * e + 4 * s * s * e
    if t == "TransformerEncoderLayer":
        s = in_shape[0] if in_shape else 1
        d = in_shape[1] if len(in_shape) > 1 else 0
        ff = _num(p.get("dim_feedforward"), 2048)
        return 8 * s * d * d + 4 * s * s * d + 4 * s * d * ff + 4 * s * d
    if t == BACKBONE_LAYER_TYPE:
        return BACKBONES[p["name"]].flops_per_pixel * _numel(in_shape[1:])
    # Flatten, Dropout (inference), Embedding (a lookup), Identity and Slice do
    # no arithmetic.
    return 0


def _merge_node_flops(node: LayerNode, in_shapes: list[Shape], out_shape: Shape) -> int:
    """Add/Concat (R4.6 composite blocks): Add is a real elementwise sum
    across branches (len(in_shapes) - 1 additions per output element);
    Concat is a pure memory op, the same "no arithmetic" bucket Flatten
    falls into above."""
    if node.type == "Add":
        return max(0, len(in_shapes) - 1) * _numel(out_shape)
    return 0  # Concat


def _decoder_flops(node: LayerNode, target: Shape, memory: Shape) -> int:
    """Masked self-attention and feed-forward on the target as for an encoder
    layer, plus cross-attention (queries from the target, keys and values from
    the memory) and a third norm."""
    t, d = target
    s = memory[0]
    ff = _num(node.params.get("dim_feedforward"), 2048)
    self_attention = 8 * t * d * d + 4 * t * t * d
    cross_attention = 4 * t * d * d + 4 * s * d * d + 4 * t * s * d
    return self_attention + cross_attention + 4 * t * d * ff + 6 * t * d


class NodeCost(BaseModel):
    id: str
    type: str
    flops: int


class CostReport(BaseModel):
    per_node: list[NodeCost]
    flops_per_sample: int
    # Forward + backward: the backward pass costs about twice the forward. A
    # frozen backbone has no backward pass.
    train_flops_per_sample: int
    param_bytes: int
    # Activations kept for the backward pass at this batch size.
    activation_bytes: int
    # Weights + gradients + optimizer state + activations. A frozen backbone
    # needs only its weights.
    training_bytes: int
    # Weights + the widest layer's input and output for one batch.
    inference_bytes: int
    batch: int


_BYTES = 4  # float32
# Extra copies of the parameters: gradients, plus the optimizer's state.
_OPTIMIZER_COPIES = {"adam": 3, "sgd": 2}


def build_cost_report(
    ir: ModelIR,
    shape_report: ShapeReport | None = None,
    batch: int = 32,
    optimizer: str = "adam",
) -> CostReport:
    """FLOP + memory estimate for a model, from its IR (R4.6, FR-5.5) — the
    server-side counterpart to apps/web/src/lib/ir-cost.ts's estimateCost,
    so programmatic consumers (the agent, docs generation) can get the same
    kind of figures the builder's footer already shows in the browser,
    without a round trip. Accepts an already-computed `shape_report` to
    avoid inferring shapes twice when the caller has one on hand."""
    report = shape_report if shape_report is not None else build_shape_report(ir)
    if not report.complete:
        # A cost estimate with holes in it is worse than none: the figures
        # would read as the model's totals while silently omitting whatever
        # the opaque block does. Callers surface this the same way they
        # already handle a model with no IR at all.
        raise IrValidationError(
            "This model contains a custom module the IR cannot describe, so its "
            "FLOP and memory cost cannot be estimated."
        )
    batch = max(1, int(batch))
    copies = _OPTIMIZER_COPIES.get(optimizer, _OPTIMIZER_COPIES["adam"])

    shapes_by_id: dict[str, Shape] = {}
    model_input: Shape = tuple(int(d) for d in ir.input_shape)
    per_node: list[NodeCost] = []
    activation_values = _numel(model_input)
    widest = 0
    frozen_flops = frozen_params = 0

    for node, node_report in zip(ir.nodes, report.nodes, strict=True):
        # Non-None for every node: the guard above rejected an incomplete report.
        out_shape: Shape = tuple(node_report.output_shape or ())
        if node.type in MERGE_LAYER_TYPES or node.type in INPUT_ROLES:
            in_shapes = [shapes_by_id[i] for i in node.inputs]
            flops = (
                _decoder_flops(node, *in_shapes)
                if node.type in INPUT_ROLES
                else _merge_node_flops(node, in_shapes, out_shape)
            )
            in_numel = sum(_numel(s) for s in in_shapes)
        else:
            in_shape = model_input if not node.inputs else shapes_by_id[node.inputs[0]]
            flops = _single_node_flops(node, in_shape, out_shape)
            in_numel = _numel(in_shape)
        if node.type == BACKBONE_LAYER_TYPE:
            if node.params["trainable"]:
                activation_values += (
                    BACKBONES[node.params["name"]].activations_per_pixel
                    * _numel(in_shape[1:])
                )
            else:
                frozen_flops += flops
                frozen_params += node_report.param_count or 0

        per_node.append(NodeCost(id=node.id, type=node.type, flops=flops))
        activation_values += _numel(out_shape)
        widest = max(widest, in_numel + _numel(out_shape))
        shapes_by_id[node.id] = out_shape

    flops_per_sample = sum(n.flops for n in per_node)
    param_bytes = report.total_params * _BYTES
    activation_bytes = batch * activation_values * _BYTES
    return CostReport(
        per_node=per_node,
        flops_per_sample=flops_per_sample,
        train_flops_per_sample=flops_per_sample * 3 - frozen_flops * 2,
        param_bytes=param_bytes,
        activation_bytes=activation_bytes,
        training_bytes=(
            param_bytes
            + (report.total_params - frozen_params) * _BYTES * copies
            + activation_bytes
        ),
        inference_bytes=param_bytes + batch * widest * _BYTES,
        batch=batch,
    )
