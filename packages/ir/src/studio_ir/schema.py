"""IR schema + layer registry.

v1 scope: sequential chains of the supported layer set (docs/01-srs.md
Appendix A), plus the two-input `TransformerDecoderLayer`, the `Slice`
tensor op, and composite Sequential/Residual/Concat blocks (R4.6):
`Add`/`Concat` nodes may take 2+ inputs, letting a branch split off an
earlier node and merge back later (a ResNet-style skip connection, or a
channel-concat block). Plus the opaque `Custom` node (R4.6, FR-5.4): a
layer whose implementation the IR cannot express, so that one
hand-written module no longer costs a model its entire diagram. This is
deliberately short of general DAG graphs (still open) — every node,
merge or not, still names its input(s) by id by referencing
already-declared nodes, so the graph is always a DAG by construction (no
cycle check needed) and always has one linear declaration order to
generate code in.
"""

import keyword
import re
from typing import Any

from pydantic import BaseModel, Field, field_validator

from studio_ir.backbones import BACKBONE_LAYER_TYPE, BACKBONES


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
        if self.output != self.nodes[-1].id:
            raise IrValidationError("Output must be the last declared node.")

        declared: set[str] = set()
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

            if node.type == CUSTOM_LAYER_TYPE:
                name = node.params.get("class_name")
                if not isinstance(name, str) or not CUSTOM_CLASS_NAME.fullmatch(name):
                    raise IrValidationError(
                        f"Node {node.id!r} (Custom) needs a class_name that is a "
                        f"Python name or dotted path (got {name!r})."
                    )
                if len(name) > 120:
                    raise IrValidationError(
                        f"Node {node.id!r} (Custom) has an implausibly long class_name."
                    )

            if node.type == SLICE_LAYER_TYPE:
                _check_slice(node)

            if node.type == BACKBONE_LAYER_TYPE:
                _check_backbone(node)
                if self.name == BACKBONE_LAYER_TYPE:
                    raise IrValidationError(
                        f"The model can't be named {BACKBONE_LAYER_TYPE}: its own code uses "
                        "that name."
                    )

            if node.type in INPUT_ROLES:
                roles = INPUT_ROLES[node.type]
                if len(node.inputs) != len(roles) or len(set(node.inputs)) != len(roles):
                    raise IrValidationError(
                        f"Node {node.id!r} ({node.type}) needs exactly {len(roles)} different "
                        f"inputs, in this order: {', '.join(roles)}."
                    )
                unknown_inputs = [i for i in node.inputs if i not in declared]
                if unknown_inputs:
                    raise IrValidationError(
                        f"Node {node.id!r} inputs {unknown_inputs} are not declared "
                        "before it (use an Identity node to name the model input as "
                        "a branch)."
                    )
            elif node.type in MERGE_LAYER_TYPES:
                # A merge node always combines already-computed branches —
                # "the raw model input" isn't one of `declared`, by design:
                # give it an explicit Identity(inputs=[]) node and reference
                # that instead, rather than overloading an empty slot here.
                if len(node.inputs) < 2:
                    raise IrValidationError(
                        f"Node {node.id!r} ({node.type}) needs at least 2 inputs to merge."
                    )
                if len(set(node.inputs)) != len(node.inputs):
                    raise IrValidationError(f"Node {node.id!r} has duplicate inputs.")
                unknown_inputs = [i for i in node.inputs if i not in declared]
                if unknown_inputs:
                    raise IrValidationError(
                        f"Node {node.id!r} inputs {unknown_inputs} are not declared "
                        "before it (use an Identity node to name the model input as "
                        "a branch)."
                    )
            else:
                # Empty inputs means "read the model's raw input" — allowed
                # for any single-input node, not just the first one, so
                # multiple branches can each start from the model input.
                if len(node.inputs) > 1 or (node.inputs and node.inputs[0] not in declared):
                    raise IrValidationError(
                        f"Node {node.id!r} must take input from the model input "
                        f"(no inputs) or exactly one already-declared node "
                        f"(got {node.inputs})."
                    )
            declared.add(node.id)

        # Every node but the final output must feed something later — an
        # unused branch (split but never merged back, or never reaching the
        # output) is a dead end the generated forward() would never compute.
        used = {i for node in self.nodes for i in node.inputs}
        for node in self.nodes:
            if node.id != self.output and node.id not in used:
                raise IrValidationError(f"Node {node.id!r} is never used by a later node.")


    def has_custom_nodes(self) -> bool:
        """True when any node is opaque, which makes this IR **lossy**: it
        describes the model's structure but not all of its implementation.
        Codegen refuses such an IR, and the source stays authoritative."""
        return any(node.type == CUSTOM_LAYER_TYPE for node in self.nodes)


def _check_slice(node: LayerNode) -> None:
    """Codegen writes these into the source as they are, so they are checked
    here as well as against the incoming shape."""
    dim, start, length = (node.params[name] for name in ("dim", "start", "length"))
    if not (
        all(type(v) is int for v in (dim, start, length))
        and 0 <= dim <= 3
        and start >= 0
        and length >= 1
    ):
        raise IrValidationError(
            f"Node {node.id!r} (Slice) needs whole numbers: dim from 0 to 3, start 0 or "
            f"more, length 1 or more (got dim={dim!r}, start={start!r}, length={length!r})."
        )


def _check_backbone(node: LayerNode) -> None:
    """Both go into the generated source, and the name picks a download."""
    name, trainable = node.params["name"], node.params["trainable"]
    if not isinstance(name, str) or name not in BACKBONES or type(trainable) is not bool:
        raise IrValidationError(
            f"Node {node.id!r} ({BACKBONE_LAYER_TYPE}) needs a name out of "
            f"{', '.join(BACKBONES)} and trainable as true or false "
            f"(got name={name!r}, trainable={trainable!r})."
        )


class LayerSpec(BaseModel):
    required: list[str] = Field(default_factory=list)
    optional: list[str] = Field(default_factory=list)


# The supported layer set (Appendix A, sequential subset).
LAYER_SPECS: dict[str, LayerSpec] = {
    "Linear": LayerSpec(required=["in_features", "out_features"], optional=["bias"]),
    "Conv1d": LayerSpec(
        required=["in_channels", "out_channels", "kernel_size"],
        optional=["stride", "padding", "bias"],
    ),
    "Conv2d": LayerSpec(
        required=["in_channels", "out_channels", "kernel_size"],
        optional=["stride", "padding", "bias"],
    ),
    "ConvTranspose2d": LayerSpec(
        required=["in_channels", "out_channels", "kernel_size"],
        optional=["stride", "padding", "output_padding", "bias"],
    ),
    "BatchNorm2d": LayerSpec(required=["num_features"]),
    "BatchNorm1d": LayerSpec(required=["num_features"]),
    "LayerNorm": LayerSpec(required=["normalized_shape"]),
    "GroupNorm": LayerSpec(required=["num_groups", "num_channels"], optional=["affine"]),
    "Identity": LayerSpec(),
    "Upsample": LayerSpec(required=["scale_factor"], optional=["mode"]),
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
    # Composite Sequential/Residual/Concat (R4.6): these take 2+ `inputs`
    # (enforced in validate_structure, not here — LayerSpec only shapes
    # `params`) instead of exactly one, and have no `nn.*` constructor of
    # their own — codegen renders them as a plain tensor expression in
    # forward() rather than a self.<id> = nn.<Type>(...) line.
    "Add": LayerSpec(),
    # The opaque custom-module node (R4.6, FR-5.4). Carries the callable's
    # name exactly as the source wrote it (`MyBlock`, `nn.Conv3d`,
    # `blocks.Residual`) and deliberately *not* its constructor arguments:
    # those are precisely what the IR could not represent, and a node that
    # recorded half of them would invite codegen to reconstruct the layer
    # wrongly rather than refuse. Produced only by `parse_model_code`, for
    # the direction that matters: a model with one hand-written block keeps
    # a real diagram for the rest of its layers instead of showing none.
    "Custom": LayerSpec(required=["class_name"]),
    # `dim` is the axis to concatenate along in *batchless* shape-space
    # (e.g. 0 for channel-concat on a (C, H, W) feature map) — codegen
    # adds 1 for the real batched tensor, the same convention Flatten's
    # start_dim already uses.
    "Concat": LayerSpec(required=["dim"]),
    # Two inputs in fixed roles, see INPUT_ROLES.
    "TransformerDecoderLayer": LayerSpec(
        required=["d_model", "nhead"], optional=["dim_feedforward", "dropout"]
    ),
    # `x[:, start:start+length]`: like Add/Concat a plain tensor op, not an
    # nn.Module. `dim` is counted without the batch dimension, as for Concat.
    "Slice": LayerSpec(required=["dim", "start", "length"]),
    # An ImageNet network without its classifier: (3, H, W) to a feature map.
    BACKBONE_LAYER_TYPE: LayerSpec(required=["name", "trainable"]),
}

# Layer types that merge 2+ branches back together instead of taking exactly
# one input — see validate_structure and the comment on LAYER_SPECS["Add"].
MERGE_LAYER_TYPES = {"Add", "Concat"}

# Layer types whose inputs are not interchangeable: `inputs[i]` plays role i.
INPUT_ROLES: dict[str, tuple[str, ...]] = {"TransformerDecoderLayer": ("target", "memory")}

SLICE_LAYER_TYPE = "Slice"

CUSTOM_LAYER_TYPE = "Custom"

# A dotted Python attribute path, which is all a custom layer's name can
# legitimately be. Validated rather than trusted because the value comes
# from parsing user source and is rendered in the diagram: free text here
# would put arbitrary source into a label.
CUSTOM_CLASS_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")

# These layer types are always rendered batch-first (our tensor convention
# throughout the platform, which PyTorch does not default to) — forced at
# codegen time, not a user-configurable IR param, and stripped back out
# when re-parsing generated code so it never becomes an "unknown param".
FORCE_BATCH_FIRST = {
    "LSTM",
    "GRU",
    "MultiheadAttention",
    "TransformerEncoderLayer",
    "TransformerDecoderLayer",
}
