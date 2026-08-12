"""IR schema + layer registry.

v1 scope: sequential chains of the supported layer set (docs/01-srs.md
Appendix A). DAG composites (residual/concat) extend `inputs` later —
the schema already carries the list.
"""

import keyword
import re
from typing import Any

from pydantic import BaseModel, Field, field_validator


class IrValidationError(ValueError):
    """Structural IR problem, with a user-facing explanation."""


class LayerNode(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    type: str
    params: dict[str, Any] = Field(default_factory=dict)
    inputs: list[str] = Field(default_factory=list)

    @field_validator("id")
    @classmethod
    def _valid_identifier(cls, v: str) -> str:
        if not re.fullmatch(r"[a-z_][a-z0-9_]*", v) or keyword.iskeyword(v):
            raise ValueError(
                f"Node id {v!r} must be a lowercase Python identifier (it becomes an attribute)."
            )
        return v


class ModelIR(BaseModel):
    name: str = Field(default="Model", pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    # Input shape WITHOUT the batch dimension, e.g. [3, 224, 224] or [20].
    input_shape: list[int] = Field(min_length=1, max_length=4)
    nodes: list[LayerNode] = Field(min_length=1)
    output: str

    def validate_structure(self) -> None:
        ids = [n.id for n in self.nodes]
        if len(set(ids)) != len(ids):
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            raise IrValidationError(f"Duplicate node ids: {dupes}.")
        known = set(ids)
        if self.output not in known:
            raise IrValidationError(f"Output node {self.output!r} does not exist.")

        previous: str | None = None
        for node in self.nodes:
            if node.type not in LAYER_SPECS:
                raise IrValidationError(
                    f"Unsupported layer type {node.type!r}. "
                    f"Supported: {sorted(LAYER_SPECS)}."
                )
            spec = LAYER_SPECS[node.type]
            missing = [p for p in spec.required if p not in node.params]
            if missing:
                raise IrValidationError(
                    f"Node {node.id!r} ({node.type}) is missing required "
                    f"parameters: {missing}."
                )
            unknown = [p for p in node.params if p not in spec.required + spec.optional]
            if unknown:
                raise IrValidationError(
                    f"Node {node.id!r} ({node.type}) has unknown parameters: {unknown}."
                )
            # v1: sequential chain — each node feeds from the previous one.
            expected = [] if previous is None else [previous]
            if node.inputs != expected:
                raise IrValidationError(
                    f"Node {node.id!r} must take input from "
                    f"{previous or 'the model input'} (sequential v1 graphs)."
                )
            previous = node.id
        if self.output != previous:
            raise IrValidationError("Output must be the last node in a sequential graph.")


class LayerSpec(BaseModel):
    required: list[str] = Field(default_factory=list)
    optional: list[str] = Field(default_factory=list)


# The supported layer set (Appendix A, sequential subset).
LAYER_SPECS: dict[str, LayerSpec] = {
    "Linear": LayerSpec(required=["in_features", "out_features"], optional=["bias"]),
    "Conv2d": LayerSpec(
        required=["in_channels", "out_channels", "kernel_size"],
        optional=["stride", "padding", "bias"],
    ),
    "BatchNorm2d": LayerSpec(required=["num_features"]),
    "BatchNorm1d": LayerSpec(required=["num_features"]),
    "LayerNorm": LayerSpec(required=["normalized_shape"]),
    "ReLU": LayerSpec(),
    "LeakyReLU": LayerSpec(optional=["negative_slope"]),
    "GELU": LayerSpec(),
    "SiLU": LayerSpec(),
    "Sigmoid": LayerSpec(),
    "Tanh": LayerSpec(),
    "Softmax": LayerSpec(optional=["dim"]),
    "Dropout": LayerSpec(optional=["p"]),
    "MaxPool2d": LayerSpec(required=["kernel_size"], optional=["stride", "padding"]),
    "AvgPool2d": LayerSpec(required=["kernel_size"], optional=["stride", "padding"]),
    "AdaptiveAvgPool2d": LayerSpec(required=["output_size"]),
    "Flatten": LayerSpec(optional=["start_dim"]),
    "Embedding": LayerSpec(required=["num_embeddings", "embedding_dim"]),
    "LSTM": LayerSpec(
        required=["input_size", "hidden_size"], optional=["num_layers", "bidirectional"]
    ),
    "GRU": LayerSpec(
        required=["input_size", "hidden_size"], optional=["num_layers", "bidirectional"]
    ),
    "MultiheadAttention": LayerSpec(required=["embed_dim", "num_heads"], optional=["dropout"]),
    "TransformerEncoderLayer": LayerSpec(
        required=["d_model", "nhead"], optional=["dim_feedforward", "dropout"]
    ),
}

# These layer types are always rendered batch-first (our tensor convention
# throughout the platform, which PyTorch does not default to) — forced at
# codegen time, not a user-configurable IR param, and stripped back out
# when re-parsing generated code so it never becomes an "unknown param".
FORCE_BATCH_FIRST = {"LSTM", "GRU", "MultiheadAttention", "TransformerEncoderLayer"}
