"""IR → PyTorch code (FR-5.4). Deterministic output: rendering the same IR
always yields byte-identical code, and parse(render(ir)) == ir."""

from typing import Any

from studio_ir.schema import ModelIR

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
}


def _render_value(value: Any) -> str:
    if isinstance(value, list):
        return "(" + ", ".join(_render_value(v) for v in value) + ")"
    return repr(value)


def _render_args(layer_type: str, params: dict[str, Any]) -> str:
    order = PARAM_ORDER.get(layer_type, sorted(params))
    parts = [f"{name}={_render_value(params[name])}" for name in order if name in params]
    return ", ".join(parts)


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
        lines.append(f"        x = self.{node.id}(x)")
    lines += ["        return x", ""]
    return "\n".join(lines)
