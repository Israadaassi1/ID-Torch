"""Shape inference + parameter counting (FR-5.5, FR-5.2).

Shapes exclude the batch dimension. Errors carry explanations suitable
for the visual builder's invalid-connection feedback.
"""

from typing import Any

from pydantic import BaseModel

from studio_ir.schema import IrValidationError, LayerNode, ModelIR

Shape = tuple[int, ...]


class ShapeError(ValueError):
    """Shape/type mismatch with a user-facing explanation."""


class NodeReport(BaseModel):
    id: str
    type: str
    output_shape: list[int]
    param_count: int


class ShapeReport(BaseModel):
    input_shape: list[int]
    nodes: list[NodeReport]
    output_shape: list[int]
    total_params: int


def _pair(value: Any) -> tuple[int, int]:
    if isinstance(value, list | tuple):
        return int(value[0]), int(value[1])
    return int(value), int(value)


def _conv_out(size: int, kernel: int, stride: int, padding: int) -> int:
    out = (size + 2 * padding - kernel) // stride + 1
    if out <= 0:
        raise ShapeError(
            f"Spatial size {size} collapses to {out} with kernel={kernel}, "
            f"stride={stride}, padding={padding} — the input is too small."
        )
    return out


def infer_node(node: LayerNode, shape: Shape) -> tuple[Shape, int]:
    """Returns (output_shape, param_count) for one node."""
    t, p = node.type, node.params

    if t == "Linear":
        if len(shape) != 1:
            raise ShapeError(
                f"{node.id}: Linear expects a flat input (F,), got {list(shape)}. "
                "Add a Flatten layer first."
            )
        if shape[0] != p["in_features"]:
            raise ShapeError(
                f"{node.id}: Linear in_features={p['in_features']} but the "
                f"incoming feature size is {shape[0]}."
            )
        params = p["in_features"] * p["out_features"]
        if p.get("bias", True):
            params += p["out_features"]
        return (int(p["out_features"]),), params

    if t == "Conv2d":
        if len(shape) != 3:
            raise ShapeError(
                f"{node.id}: Conv2d expects (C, H, W), got {list(shape)}."
            )
        c, h, w = shape
        if c != p["in_channels"]:
            raise ShapeError(
                f"{node.id}: Conv2d in_channels={p['in_channels']} but the "
                f"incoming tensor has {c} channels."
            )
        kh, kw = _pair(p["kernel_size"])
        sh, sw = _pair(p.get("stride", 1))
        ph, pw = _pair(p.get("padding", 0))
        out_c = int(p["out_channels"])
        out_shape = (out_c, _conv_out(h, kh, sh, ph), _conv_out(w, kw, sw, pw))
        params = out_c * (c * kh * kw)
        if p.get("bias", True):
            params += out_c
        return out_shape, params

    if t in ("BatchNorm2d", "BatchNorm1d"):
        expected_rank = 3 if t == "BatchNorm2d" else 1
        if len(shape) != expected_rank or shape[0] != p["num_features"]:
            raise ShapeError(
                f"{node.id}: {t} num_features={p['num_features']} does not match "
                f"incoming shape {list(shape)}."
            )
        return shape, 2 * int(p["num_features"])

    if t == "LayerNorm":
        normalized = p["normalized_shape"]
        n = int(normalized if isinstance(normalized, int) else normalized[0])
        if shape[-1] != n:
            raise ShapeError(
                f"{node.id}: LayerNorm normalized_shape={n} does not match the "
                f"last dimension of {list(shape)}."
            )
        return shape, 2 * n

    if t in ("ReLU", "LeakyReLU", "GELU", "SiLU", "Sigmoid", "Tanh", "Softmax", "Dropout"):
        return shape, 0

    if t in ("MaxPool2d", "AvgPool2d"):
        if len(shape) != 3:
            raise ShapeError(f"{node.id}: {t} expects (C, H, W), got {list(shape)}.")
        c, h, w = shape
        kh, kw = _pair(p["kernel_size"])
        sh, sw = _pair(p.get("stride", p["kernel_size"]))
        ph, pw = _pair(p.get("padding", 0))
        return (c, _conv_out(h, kh, sh, ph), _conv_out(w, kw, sw, pw)), 0

    if t == "AdaptiveAvgPool2d":
        if len(shape) != 3:
            raise ShapeError(f"{node.id}: AdaptiveAvgPool2d expects (C, H, W).")
        oh, ow = _pair(p["output_size"])
        return (shape[0], oh, ow), 0

    if t == "Flatten":
        start = int(p.get("start_dim", 1))
        # Batchless shapes: forward start_dim=1 flattens everything here.
        if start != 1:
            raise ShapeError(f"{node.id}: only start_dim=1 is supported in v1.")
        total = 1
        for dim in shape:
            total *= dim
        return (total,), 0

    if t == "Embedding":
        # Input: (seq_len,) of token ids → (seq_len, embedding_dim)
        if len(shape) != 1:
            raise ShapeError(f"{node.id}: Embedding expects (seq_len,), got {list(shape)}.")
        dim = int(p["embedding_dim"])
        return (shape[0], dim), int(p["num_embeddings"]) * dim

    if t in ("LSTM", "GRU"):
        if len(shape) != 2:
            raise ShapeError(f"{node.id}: {t} expects (seq_len, input_size), got {list(shape)}.")
        seq_len, input_size = shape
        if input_size != p["input_size"]:
            raise ShapeError(
                f"{node.id}: {t} input_size={p['input_size']} but the incoming "
                f"feature size is {input_size}."
            )
        hidden = int(p["hidden_size"])
        num_layers = int(p.get("num_layers", 1))
        bidirectional = bool(p.get("bidirectional", False))
        directions = 2 if bidirectional else 1
        gates = 4 if t == "LSTM" else 3
        params = 0
        layer_input = input_size
        for _ in range(num_layers):
            for _ in range(directions):
                params += gates * hidden * (layer_input + hidden + 2)
            layer_input = hidden * directions
        # Many-to-one: only the final hidden state feeds the rest of the
        # graph (the usual RNN-for-classification pooling), not the full
        # per-step sequence.
        return (hidden * directions,), params

    if t == "MultiheadAttention":
        if len(shape) != 2:
            raise ShapeError(
                f"{node.id}: MultiheadAttention expects (seq_len, embed_dim), got {list(shape)}."
            )
        seq_len, embed_dim = shape
        if embed_dim != p["embed_dim"]:
            raise ShapeError(
                f"{node.id}: MultiheadAttention embed_dim={p['embed_dim']} but the "
                f"incoming feature size is {embed_dim}."
            )
        if embed_dim % p["num_heads"] != 0:
            raise ShapeError(
                f"{node.id}: embed_dim={embed_dim} must be divisible by "
                f"num_heads={p['num_heads']}."
            )
        # in_proj (Q/K/V combined) + out_proj.
        params = 4 * embed_dim * embed_dim + 4 * embed_dim
        return (seq_len, embed_dim), params  # self-attention preserves shape

    if t == "TransformerEncoderLayer":
        if len(shape) != 2:
            raise ShapeError(
                f"{node.id}: TransformerEncoderLayer expects (seq_len, d_model), "
                f"got {list(shape)}."
            )
        seq_len, d_model = shape
        if d_model != p["d_model"]:
            raise ShapeError(
                f"{node.id}: TransformerEncoderLayer d_model={p['d_model']} but the "
                f"incoming feature size is {d_model}."
            )
        if d_model % p["nhead"] != 0:
            raise ShapeError(
                f"{node.id}: d_model={d_model} must be divisible by nhead={p['nhead']}."
            )
        dim_feedforward = int(p.get("dim_feedforward", 2048))
        attn_params = 4 * d_model * d_model + 4 * d_model
        ff_params = (d_model * dim_feedforward + dim_feedforward) + (
            dim_feedforward * d_model + d_model
        )
        norm_params = 2 * (2 * d_model)  # two LayerNorms
        return (seq_len, d_model), attn_params + ff_params + norm_params

    raise IrValidationError(f"No shape rule for layer type {t!r}.")


def build_shape_report(ir: ModelIR) -> ShapeReport:
    ir.validate_structure()
    shape: Shape = tuple(int(d) for d in ir.input_shape)
    nodes: list[NodeReport] = []
    total = 0
    for node in ir.nodes:
        shape, params = infer_node(node, shape)
        total += params
        nodes.append(
            NodeReport(
                id=node.id, type=node.type, output_shape=list(shape), param_count=params
            )
        )
    return ShapeReport(
        input_shape=list(ir.input_shape),
        nodes=nodes,
        output_shape=list(shape),
        total_params=total,
    )
