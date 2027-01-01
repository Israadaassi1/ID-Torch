"""IR → PyTorch code (FR-5.4). Deterministic output: rendering the same IR
always yields byte-identical code, and parse(render(ir)) == ir — except for
composite Residual/Concat graphs (R4.6, those with Add or Concat), which
render but don't yet round-trip; see _forward_lines_dag's docstring. An IR carrying an
opaque `Custom` node is refused outright rather than rendered: see
render_model_code. The round-trip therefore stays exact in the direction it
is claimed — code the IR fully describes — instead of becoming approximate
for everything."""

from typing import Any

from studio_ir.backbones import BACKBONE_IMPORT, BACKBONE_LAYER_TYPE, BACKBONE_SOURCE
from studio_ir.schema import (
    FORCE_BATCH_FIRST,
    INPUT_ROLES,
    MERGE_LAYER_TYPES,
    SLICE_LAYER_TYPE,
    IrValidationError,
    ModelIR,
)

# Parameter render order per layer keeps output stable.
PARAM_ORDER: dict[str, list[str]] = {
    "Linear": ["in_features", "out_features", "bias"],
    "Conv1d": ["in_channels", "out_channels", "kernel_size", "stride", "padding", "bias"],
    "Conv2d": ["in_channels", "out_channels", "kernel_size", "stride", "padding", "bias"],
    "ConvTranspose2d": [
        "in_channels", "out_channels", "kernel_size", "stride", "padding",
        "output_padding", "bias",
    ],
    "BatchNorm2d": ["num_features"],
    "BatchNorm1d": ["num_features"],
    "LayerNorm": ["normalized_shape"],
    "GroupNorm": ["num_groups", "num_channels", "affine"],
    "Upsample": ["scale_factor", "mode"],
    "LeakyReLU": ["negative_slope"],
    "Softmax": ["dim"],
    "Dropout": ["p"],
    "MaxPool2d": ["kernel_size", "stride", "padding"],
    "AvgPool2d": ["kernel_size", "stride", "padding"],
    "AdaptiveAvgPool2d": ["output_size"],
    "Flatten": ["start_dim"],
    "Embedding": ["num_embeddings", "embedding_dim"],
    "LSTM": ["input_size", "hidden_size", "num_layers", "bidirectional"],
    "GRU": ["input_size", "hidden_size", "num_layers", "bidirectional"],
    "MultiheadAttention": ["embed_dim", "num_heads", "dropout"],
    "TransformerEncoderLayer": ["d_model", "nhead", "dim_feedforward", "dropout"],
    "TransformerDecoderLayer": ["d_model", "nhead", "dim_feedforward", "dropout"],
    BACKBONE_LAYER_TYPE: ["name", "trainable"],
}

def _render_value(value: Any) -> str:
    if isinstance(value, list):
        return "(" + ", ".join(_render_value(v) for v in value) + ")"
    return repr(value)


def _render_args(layer_type: str, params: dict[str, Any]) -> str:
    order = PARAM_ORDER.get(layer_type, sorted(params))
    parts = [f"{name}={_render_value(params[name])}" for name in order if name in params]
    if layer_type in FORCE_BATCH_FIRST:
        parts.append("batch_first=True")
    return ", ".join(parts)


def _forward_lines(node: Any) -> list[str]:
    """Most layers are a single `x = self.<id>(x)`. LSTM/GRU return a
    (output, hidden) tuple — we keep only the final hidden state (the
    standard many-to-one pooling for classification) — and self-attention
    needs three positional args (Q=K=V=x) and discards the attention
    weights it also returns. Only used for purely sequential graphs — see
    _is_pure_sequential; branching/merge graphs use _forward_lines_dag."""
    t, p = node.type, node.params
    if t in ("LSTM", "GRU"):
        bidirectional = bool(p.get("bidirectional", False))
        pick = "torch.cat([h_n[-2], h_n[-1]], dim=-1)" if bidirectional else "h_n[-1]"
        unpack = "_, (h_n, _c_n)" if t == "LSTM" else "_, h_n"
        return [f"        {unpack} = self.{node.id}(x)", f"        x = {pick}"]
    if t == "MultiheadAttention":
        return [f"        x, _ = self.{node.id}(x, x, x)"]
    return [f"        x = self.{node.id}(x)"]


def _is_pure_sequential(ir: ModelIR) -> bool:
    """True for every graph this module used to support before R4.6's merge
    blocks: each node feeds from exactly the node declared right before it.
    Rendered with the original single-`x` forward() (unchanged, so every
    existing generated model and round-trip test is unaffected)."""
    previous: str | None = None
    for node in ir.nodes:
        # A slice has no module to carry its id, so its variable does.
        if node.type == SLICE_LAYER_TYPE:
            return False
        if node.inputs != ([] if previous is None else [previous]):
            return False
        previous = node.id
    return True


def _var(node_id: str) -> str:
    return f"v_{node_id}"


def _forward_lines_dag(node: Any, input_var: str | list[str]) -> list[str]:
    """Named-variable forward for a branching/merge graph: every node gets
    its own `v_<id>`, read from `input_var` (one name, or — for Add/Concat —
    the list of every branch's name) instead of a single reused `x`.

    parse.py reads this pattern back only for graphs with a Slice or a
    TransformerDecoderLayer and no Add/Concat. The others — like LSTM/GRU/
    MultiheadAttention's own forward bodies, a composite-block model renders
    correctly but re-parses as opaque/custom code (returns None), the same
    documented, safe fallback this module already uses for those layers."""
    t, p = node.type, node.params
    out = _var(node.id)
    if t == "Add":
        assert isinstance(input_var, list)
        return [f"        {out} = " + " + ".join(input_var)]
    if t == "Concat":
        assert isinstance(input_var, list)
        dim = int(p["dim"]) + 1  # +1: codegen always runs with a batch dim.
        return [f"        {out} = torch.cat([{', '.join(input_var)}], dim={dim})"]
    if t in INPUT_ROLES:
        assert isinstance(input_var, list)
        target, memory = input_var
        # Always causal. Sized from the tensor so it follows the target length,
        # also in a traced or exported model.
        return [
            f"        {out} = self.{node.id}(",
            f"            {target},",
            f"            {memory},",
            "            tgt_mask=torch.triu(",
            "                torch.full(",
            f"                    ({target}.size(1), {target}.size(1)),",
            '                    float("-inf"),',
            f"                    device={target}.device,",
            f"                    dtype={target}.dtype,",
            "                ),",
            "                diagonal=1,",
            "            ),",
            "        )",
        ]
    assert isinstance(input_var, str)
    if t == SLICE_LAYER_TYPE:
        dim, start = int(p["dim"]), int(p["start"])
        index = ", ".join([":"] * (dim + 1) + [f"{start}:{start + int(p['length'])}"])
        return [f"        {out} = {input_var}[{index}]"]
    if t in ("LSTM", "GRU"):
        bidirectional = bool(p.get("bidirectional", False))
        pick = "torch.cat([h_n[-2], h_n[-1]], dim=-1)" if bidirectional else "h_n[-1]"
        unpack = "_, (h_n, _c_n)" if t == "LSTM" else "_, h_n"
        return [f"        {unpack} = self.{node.id}({input_var})", f"        {out} = {pick}"]
    if t == "MultiheadAttention":
        return [f"        {out}, _ = self.{node.id}({input_var}, {input_var}, {input_var})"]
    return [f"        {out} = self.{node.id}({input_var})"]


def render_model_code(ir: ModelIR) -> str:
    ir.validate_structure()
    if ir.has_custom_nodes():
        # Refused rather than approximated. An opaque node records a custom
        # module's *name*, never its body, so there is nothing to render
        # except a call to a class this file would not define — and writing
        # that over the user's working model.py would replace code that
        # runs with code that cannot import. Parsing such a model is
        # supported (it keeps a real diagram for the rest of the layers);
        # regenerating it is not, and the source stays authoritative.
        raise IrValidationError(
            "This model contains a custom module the IR cannot describe, so code "
            "cannot be generated from it. Edit the model's source directly."
        )
    sequential = _is_pure_sequential(ir)
    has_backbone = any(node.type == BACKBONE_LAYER_TYPE for node in ir.nodes)
    lines = [
        "import torch",
        "from torch import nn",
        *([BACKBONE_IMPORT] if has_backbone else []),
        "",
        "",
        f"class {ir.name}(nn.Module):",
        f'    """Input shape: {tuple(ir.input_shape)} (batch dimension excluded)."""',
        "",
        "    def __init__(self) -> None:",
        "        super().__init__()",
    ]
    for node in ir.nodes:
        if node.type in MERGE_LAYER_TYPES or node.type == SLICE_LAYER_TYPE:
            continue  # plain tensor ops, not nn.Modules
        args = _render_args(node.type, node.params)
        prefix = "" if node.type == BACKBONE_LAYER_TYPE else "nn."
        lines.append(f"        self.{node.id} = {prefix}{node.type}({args})")
    lines += ["", "    def forward(self, x: torch.Tensor) -> torch.Tensor:"]
    if sequential:
        for node in ir.nodes:
            lines.extend(_forward_lines(node))
        lines += ["        return x", ""]
    else:
        for node in ir.nodes:
            input_var: str | list[str]
            if not node.inputs:
                input_var = "x"
            elif node.type in MERGE_LAYER_TYPES or node.type in INPUT_ROLES:
                input_var = [_var(i) for i in node.inputs]
            else:
                input_var = _var(node.inputs[0])
            lines.extend(_forward_lines_dag(node, input_var))
        lines += [f"        return {_var(ir.output)}", ""]
    if has_backbone:
        # After the model: the parser takes the first module class as the model.
        lines += ["", BACKBONE_SOURCE]
    return "\n".join(lines)
