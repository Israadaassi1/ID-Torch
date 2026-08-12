"""IR → PyTorch code (FR-5.4). Deterministic output: rendering the same IR
always yields byte-identical code, and parse(render(ir)) == ir."""

from typing import Any

from studio_ir.schema import FORCE_BATCH_FIRST, ModelIR

# Parameter render order per layer keeps output stable.
PARAM_ORDER: dict[str, list[str]] = {
    "Linear": ["in_features", "out_features", "bias"],
    "Conv2d": ["in_channels", "out_channels", "kernel_size", "stride", "padding", "bias"],
    "BatchNorm2d": ["num_features"],
    "BatchNorm1d": ["num_features"],
    "LayerNorm": ["normalized_shape"],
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
    weights it also returns."""
    t, p = node.type, node.params
    if t in ("LSTM", "GRU"):
        bidirectional = bool(p.get("bidirectional", False))
        pick = "torch.cat([h_n[-2], h_n[-1]], dim=-1)" if bidirectional else "h_n[-1]"
        unpack = "_, (h_n, _c_n)" if t == "LSTM" else "_, h_n"
        return [f"        {unpack} = self.{node.id}(x)", f"        x = {pick}"]
    if t == "MultiheadAttention":
        return [f"        x, _ = self.{node.id}(x, x, x)"]
    return [f"        x = self.{node.id}(x)"]


def render_model_code(ir: ModelIR) -> str:
    ir.validate_structure()
    lines = [
        "import torch",
        "from torch import nn",
        "",
        "",
        f"class {ir.name}(nn.Module):",
        f'    """Input shape: {tuple(ir.input_shape)} (batch dimension excluded)."""',
        "",
        "    def __init__(self) -> None:",
        "        super().__init__()",
    ]
    for node in ir.nodes:
        args = _render_args(node.type, node.params)
        lines.append(f"        self.{node.id} = nn.{node.type}({args})")
    lines += ["", "    def forward(self, x: torch.Tensor) -> torch.Tensor:"]
    for node in ir.nodes:
        lines.extend(_forward_lines(node))
    lines += ["        return x", ""]
    return "\n".join(lines)
