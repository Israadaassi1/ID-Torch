"""Shape inference + parameter counting (FR-5.5, FR-5.2).

Shapes exclude the batch dimension. Errors carry explanations suitable
for the visual builder's invalid-connection feedback.
"""

from typing import Any

from pydantic import BaseModel

from studio_ir.backbones import BACKBONE_LAYER_TYPE, BACKBONES, MIN_SIZE, feature_size
from studio_ir.schema import (
    CUSTOM_LAYER_TYPE,
    INPUT_ROLES,
    MERGE_LAYER_TYPES,
    IrValidationError,
    LayerNode,
    ModelIR,
)

Shape = tuple[int, ...]


class ShapeError(ValueError):
    """Shape/type mismatch with a user-facing explanation."""


class NodeReport(BaseModel):
    id: str
    type: str
    # None means genuinely unknown, which happens from an opaque `Custom`
    # node onward (R4.6, FR-5.4). Deliberately not a placeholder shape: a
    # fabricated number here would flow into the cost report and the
    # builder's footer as though it had been inferred.
    output_shape: list[int] | None
    param_count: int | None


class ShapeReport(BaseModel):
    input_shape: list[int]
    nodes: list[NodeReport]
    output_shape: list[int] | None
    # The sum of the *known* parameter counts only, which is why `complete`
    # travels with it — a total that silently omits an opaque block's
    # weights must not be read as the model's parameter count.
    total_params: int
    complete: bool = True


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


def _conv_transpose_out(
    size: int, kernel: int, stride: int, padding: int, output_padding: int
) -> int:
    out = (size - 1) * stride - 2 * padding + kernel + output_padding
    if out <= 0:
        raise ShapeError(
            f"Spatial size {size} collapses to {out} with kernel={kernel}, "
            f"stride={stride}, padding={padding}, output_padding={output_padding}."
        )
    return out


def infer_node(node: LayerNode, shape: Shape) -> tuple[Shape, int]:
    """Returns (output_shape, param_count) for one node."""
    t, p = node.type, node.params

    if t == "Linear":
        # (F,), or a sequence (seq_len, F): nn.Linear maps the last dimension,
        # which is how a decoder's output becomes per-position logits.
        per_position = len(shape) == 2 and shape[-1] == p["in_features"]
        if len(shape) != 1 and not per_position:
            raise ShapeError(
                f"{node.id}: Linear expects a flat input (F,), got {list(shape)}. "
                "Add a Flatten layer first."
            )
        if shape[-1] != p["in_features"]:
            raise ShapeError(
                f"{node.id}: Linear in_features={p['in_features']} but the "
                f"incoming feature size is {shape[0]}."
            )
        params = p["in_features"] * p["out_features"]
        if p.get("bias", True):
            params += p["out_features"]
        return (*shape[:-1], int(p["out_features"])), params

    if t == "Conv1d":
        if len(shape) != 2:
            raise ShapeError(f"{node.id}: Conv1d expects (C, L), got {list(shape)}.")
        c, length = shape
        if c != p["in_channels"]:
            raise ShapeError(
                f"{node.id}: Conv1d in_channels={p['in_channels']} but the "
                f"incoming tensor has {c} channels."
            )
        kernel = int(p["kernel_size"])
        stride = int(p.get("stride", 1))
        padding = int(p.get("padding", 0))
        out_c = int(p["out_channels"])
        out_shape: Shape = (out_c, _conv_out(length, kernel, stride, padding))
        params = out_c * (c * kernel)
        if p.get("bias", True):
            params += out_c
        return out_shape, params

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

    if t == "ConvTranspose2d":
        if len(shape) != 3:
            raise ShapeError(f"{node.id}: ConvTranspose2d expects (C, H, W), got {list(shape)}.")
        c, h, w = shape
        if c != p["in_channels"]:
            raise ShapeError(
                f"{node.id}: ConvTranspose2d in_channels={p['in_channels']} but the "
                f"incoming tensor has {c} channels."
            )
        kh, kw = _pair(p["kernel_size"])
        sh, sw = _pair(p.get("stride", 1))
        ph, pw = _pair(p.get("padding", 0))
        oph, opw = _pair(p.get("output_padding", 0))
        out_c = int(p["out_channels"])
        out_shape = (
            out_c,
            _conv_transpose_out(h, kh, sh, ph, oph),
            _conv_transpose_out(w, kw, sw, pw, opw),
        )
        # ConvTranspose2d's weight is shaped (in_channels, out_channels, kH, kW)
        # — the transpose of a regular conv's (out, in, kH, kW).
        params = c * out_c * kh * kw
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

    if t == "GroupNorm":
        if len(shape) != 3 or shape[0] != p["num_channels"]:
            raise ShapeError(
                f"{node.id}: GroupNorm num_channels={p['num_channels']} does not "
                f"match incoming shape {list(shape)} (expects (C, H, W))."
            )
        num_groups, num_channels = int(p["num_groups"]), int(p["num_channels"])
        if num_channels % num_groups != 0:
            raise ShapeError(
                f"{node.id}: GroupNorm num_channels={num_channels} must be divisible "
                f"by num_groups={num_groups}."
            )
        affine = bool(p.get("affine", True))
        return shape, 2 * num_channels if affine else 0

    if t == "LayerNorm":
        normalized = p["normalized_shape"]
        n = int(normalized if isinstance(normalized, int) else normalized[0])
        if shape[-1] != n:
            raise ShapeError(
                f"{node.id}: LayerNorm normalized_shape={n} does not match the "
                f"last dimension of {list(shape)}."
            )
        return shape, 2 * n

    if t in (
        "ReLU", "LeakyReLU", "GELU", "SiLU", "Sigmoid", "Tanh", "Softmax", "Dropout", "Identity"
    ):
        return shape, 0

    if t == "Upsample":
        if len(shape) != 3:
            raise ShapeError(f"{node.id}: Upsample expects (C, H, W), got {list(shape)}.")
        c, h, w = shape
        sh, sw = _pair(p["scale_factor"])
        return (c, int(h * sh), int(w * sw)), 0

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

    if t == "Slice":
        dim, start, length = int(p["dim"]), int(p["start"]), int(p["length"])
        if dim >= len(shape):
            raise ShapeError(
                f"{node.id}: Slice dim={dim} is out of range for the incoming shape {list(shape)}."
            )
        # Python would silently return fewer positions.
        if start + length > shape[dim]:
            raise ShapeError(
                f"{node.id}: Slice takes positions {start} to {start + length} of dim {dim}, "
                f"but the incoming shape is {list(shape)}."
            )
        return (*shape[:dim], length, *shape[dim + 1 :]), 0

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

    if t == BACKBONE_LAYER_TYPE:
        if len(shape) != 3 or shape[0] != 3:
            raise ShapeError(
                f"{node.id}: {t} expects a colour image (3, H, W), got {list(shape)}."
            )
        if min(shape[1:]) < MIN_SIZE:
            raise ShapeError(
                f"{node.id}: {t} needs images of at least {MIN_SIZE} x {MIN_SIZE}, "
                f"got {shape[1]} x {shape[2]}."
            )
        backbone = BACKBONES[p["name"]]
        size = (feature_size(shape[1]), feature_size(shape[2]))
        return (backbone.channels, *size), backbone.params

    raise IrValidationError(f"No shape rule for layer type {t!r}.")


def _infer_decoder(node: LayerNode, shapes: list[Shape]) -> tuple[Shape, int]:
    d_model, nhead = int(node.params["d_model"]), int(node.params["nhead"])
    for role, shape in zip(INPUT_ROLES[node.type], shapes, strict=True):
        if len(shape) != 2:
            raise ShapeError(
                f"{node.id}: {node.type} {role} expects (seq_len, d_model), got {list(shape)}."
            )
        if shape[1] != d_model:
            raise ShapeError(
                f"{node.id}: {node.type} d_model={d_model} but the {role} feature size "
                f"is {shape[1]}."
            )
    if d_model % nhead != 0:
        raise ShapeError(f"{node.id}: d_model={d_model} must be divisible by nhead={nhead}.")
    ff = int(node.params.get("dim_feedforward", 2048))
    attn_params = 2 * (4 * d_model * d_model + 4 * d_model)  # self + cross
    ff_params = (d_model * ff + ff) + (ff * d_model + d_model)
    norm_params = 3 * (2 * d_model)
    return shapes[0], attn_params + ff_params + norm_params


def infer_merge_node(node: LayerNode, shapes: list[Shape]) -> tuple[Shape, int]:
    """Returns (output_shape, param_count) for an Add/Concat merge node —
    these combine 2+ branches (residual/concat blocks, R4.6) instead of
    transforming a single input, so they take the whole list of each
    branch's shape rather than one. Also the two-role decoder layer."""
    t, p = node.type, node.params

    if t in INPUT_ROLES:
        return _infer_decoder(node, shapes)

    if t == "Add":
        first = shapes[0]
        for s in shapes[1:]:
            if s != first:
                raise ShapeError(
                    f"{node.id}: Add needs identical shapes on every branch, got "
                    f"{[list(s) for s in shapes]}."
                )
        return first, 0

    if t == "Concat":
        dim = int(p["dim"])
        rank = len(shapes[0])
        if not (0 <= dim < rank):
            raise ShapeError(
                f"{node.id}: Concat dim={dim} is out of range for rank-{rank} "
                f"shapes {[list(s) for s in shapes]}."
            )
        for s in shapes[1:]:
            if len(s) != rank:
                raise ShapeError(
                    f"{node.id}: Concat needs the same rank on every branch, got "
                    f"{[list(s) for s in shapes]}."
                )
            mismatched = [i for i in range(rank) if i != dim and s[i] != shapes[0][i]]
            if mismatched:
                raise ShapeError(
                    f"{node.id}: Concat branches must match on every axis except "
                    f"dim={dim}, got {[list(s) for s in shapes]}."
                )
        merged = list(shapes[0])
        merged[dim] = sum(s[dim] for s in shapes)
        return tuple(merged), 0

    raise IrValidationError(f"No merge-shape rule for layer type {t!r}.")


def build_shape_report(ir: ModelIR) -> ShapeReport:
    ir.validate_structure()
    model_input: Shape = tuple(int(d) for d in ir.input_shape)
    # A missing entry means "unknown", which is why this is Shape | None
    # rather than a dict that simply lacks the key: a node downstream of an
    # opaque block has a *known* answer — that its input is unknowable —
    # and that has to propagate rather than look like a lookup bug.
    shapes_by_id: dict[str, Shape | None] = {}
    nodes: list[NodeReport] = []
    total = 0
    for node in ir.nodes:
        shape: Shape | None
        params: int | None
        if node.type == CUSTOM_LAYER_TYPE:
            # The whole point of the opaque node: its output shape and its
            # weight count are both unknowable from the source alone.
            shape, params = None, None
        elif node.type in MERGE_LAYER_TYPES or node.type in INPUT_ROLES:
            branch_shapes = [shapes_by_id[i] for i in node.inputs]
            if any(s is None for s in branch_shapes):
                shape, params = None, None
            else:
                shape, params = infer_merge_node(
                    node, [s for s in branch_shapes if s is not None]
                )
        else:
            in_shape = model_input if not node.inputs else shapes_by_id[node.inputs[0]]
            if in_shape is None:
                # Unknown in, unknown out. Inference cannot resume after an
                # opaque node, so everything downstream of one is unknown
                # too — not an error, just not knowable.
                shape, params = None, None
            else:
                shape, params = infer_node(node, in_shape)

        shapes_by_id[node.id] = shape
        total += params or 0
        nodes.append(
            NodeReport(
                id=node.id,
                type=node.type,
                output_shape=None if shape is None else list(shape),
                param_count=params,
            )
        )
    output_shape = shapes_by_id[ir.output]
    return ShapeReport(
        input_shape=list(ir.input_shape),
        nodes=nodes,
        output_shape=None if output_shape is None else list(output_shape),
        total_params=total,
        complete=all(n.output_shape is not None for n in nodes),
    )
