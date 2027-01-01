"""PyTorch code → IR (FR-5.4), AST-based.

Recognizes the shape codegen produces (and hand-written equivalents):
an nn.Module subclass whose __init__ assigns `self.<id> = nn.<Type>(...)`
and whose forward is a sequential `x = self.<id>(x)` chain, where a step
may also be a slice such as `x = x[:, 2:6]`. A graph with a Slice or a
TransformerDecoderLayer is also read back from the named-variable form that
codegen writes for it.

Degrades per *node* rather than per model (R4.6, FR-5.4): a layer the
IR cannot express becomes an opaque `Custom` node, so one hand-written
block no longer costs a model its entire diagram — previously the first
such assignment made the whole model unparseable and the UI showed no
graph at all. Still returns None when the model's *structure* is
unknowable (no nn.Module class, a forward that is not a straight
`x = self.<id>(x)` chain, no determinable input shape): there is nothing
to draw if the wiring itself cannot be read, and guessing one would be
worse than admitting it.
"""

import ast
from typing import Any

from studio_ir.backbones import BACKBONE_LAYER_TYPE, BACKBONES, has_backbone_class
from studio_ir.codegen import render_model_code
from studio_ir.schema import (
    CUSTOM_CLASS_NAME,
    CUSTOM_LAYER_TYPE,
    FORCE_BATCH_FIRST,
    INPUT_ROLES,
    LAYER_SPECS,
    SLICE_LAYER_TYPE,
    LayerNode,
    ModelIR,
)


def parse_model_code(source: str, input_shape: list[int] | None = None) -> ModelIR | None:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None

    cls = _find_module_class(tree)
    if cls is None:
        return None

    layers = _parse_init(cls, has_backbone_class(tree))
    if layers is None:
        return None
    steps = _parse_forward(cls)
    named = steps is None
    nodes = _named_nodes(cls, layers) if steps is None else _chain_nodes(layers, steps)
    if not nodes:
        return None

    resolved_shape = input_shape or _shape_from_docstring(cls) or _shape_from_first_node(nodes)
    if resolved_shape is None:
        return None  # can't determine the input contract → treat as custom
    ir = ModelIR(
        name=cls.name,
        input_shape=resolved_shape,
        nodes=nodes,
        output=nodes[-1].id,
    )
    try:
        ir.validate_structure()
        # The named form has inputs and a mask to get wrong: accept it only if
        # this IR would generate the very same forward().
        if named and not _same_forward(cls, render_model_code(ir)):
            return None
    except ValueError:
        return None
    return ir


def _chain_nodes(
    layers: dict[str, tuple[str, dict[str, Any]]], steps: list[str | dict[str, int]]
) -> list[LayerNode] | None:
    used = [s for s in steps if isinstance(s, str)]
    if set(used) != set(layers) or len(used) != len(layers):
        return None  # forward doesn't use exactly the declared layers

    nodes: list[LayerNode] = []
    number = 0
    for step in steps:
        if isinstance(step, str):
            layer_id = step
            layer_type, params = layers[step]
            if layer_type in INPUT_ROLES:
                # One argument where the layer takes two: not something the IR
                # can describe.
                layer_type, params = CUSTOM_LAYER_TYPE, {"class_name": f"nn.{layer_type}"}
        else:
            number += 1
            while f"slice_{number}" in layers:
                number += 1
            layer_id, layer_type, params = f"slice_{number}", SLICE_LAYER_TYPE, dict(step)
        inputs = [nodes[-1].id] if nodes else []
        nodes.append(LayerNode(id=layer_id, type=layer_type, params=params, inputs=inputs))
    return nodes


def _named_nodes(
    cls: ast.ClassDef, layers: dict[str, tuple[str, dict[str, Any]]]
) -> list[LayerNode] | None:
    """`v_<id> = ...` statements. Add/Concat graphs are deliberately not read."""
    forward = _method(cls, "forward")
    if forward is None:
        return None
    nodes: list[LayerNode] = []
    used: list[str] = []
    for stmt in forward.body[:-1]:
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1):
            return None
        target, value = stmt.targets[0], stmt.value
        if not (isinstance(target, ast.Name) and target.id.startswith("v_")):
            return None
        layer_id = target.id[2:]
        sliced = _parse_slice(value)
        if sliced is not None:
            names, params = [sliced[0]], dict(sliced[1])
            layer_type = SLICE_LAYER_TYPE
        elif (
            isinstance(value, ast.Call)
            and _self_attribute(value.func) == layer_id
            and layer_id in layers
            and all(isinstance(a, ast.Name) for a in value.args)
        ):
            names = [a.id for a in value.args if isinstance(a, ast.Name)]
            layer_type, params = layers[layer_id]
            used.append(layer_id)
        else:
            return None
        if names != ["x"] and not all(n.startswith("v_") for n in names):
            return None
        inputs = [] if names == ["x"] else [n[2:] for n in names]
        try:
            nodes.append(LayerNode(id=layer_id, type=layer_type, params=params, inputs=inputs))
        except ValueError:
            return None
    if sorted(used) != sorted(layers):
        return None
    if not any(n.type == SLICE_LAYER_TYPE or n.type in INPUT_ROLES for n in nodes):
        return None
    return nodes


def _same_forward(cls: ast.ClassDef, rendered: str) -> bool:
    other = _find_module_class(ast.parse(rendered))
    assert other is not None
    mine, theirs = _method(cls, "forward"), _method(other, "forward")
    assert mine is not None and theirs is not None
    return [ast.dump(s) for s in mine.body] == [ast.dump(s) for s in theirs.body]


def _self_attribute(node: ast.expr) -> str | None:
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return node.attr if node.value.id == "self" else None
    return None


def _parse_slice(node: ast.expr) -> tuple[str, dict[str, int]] | None:
    """`<name>[:, ..., a:b]`: the batch axis and any before `dim` taken whole."""
    if not (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)):
        return None
    parts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
    slices = [p for p in parts if isinstance(p, ast.Slice) and p.step is None]
    if len(parts) < 2 or len(slices) != len(parts):
        return None
    if any(p.lower is not None or p.upper is not None for p in slices[:-1]):
        return None
    lower, upper = slices[-1].lower, slices[-1].upper
    start = 0 if lower is None else _literal(lower)
    end = None if upper is None else _literal(upper)
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        return None
    return node.value.id, {"dim": len(parts) - 2, "start": start, "length": end - start}


def _find_module_class(tree: ast.Module) -> ast.ClassDef | None:
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef):
            for base in stmt.bases:
                if (
                    isinstance(base, ast.Attribute)
                    and base.attr == "Module"
                    and isinstance(base.value, ast.Name)
                    and base.value.id == "nn"
                ):
                    return stmt
    return None


def _parse_init(
    cls: ast.ClassDef, backbone_known: bool = False
) -> dict[str, tuple[str, dict[str, Any]]] | None:
    """`backbone_known`: the file's PretrainedBackbone is the generated class. An
    edited one stays opaque, or saving from the builder would undo the edit."""
    init = _method(cls, "__init__")
    if init is None:
        return None
    layers: dict[str, tuple[str, dict[str, Any]]] = {}
    for stmt in init.body:
        # self.<id> = nn.<Type>(...)
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1):
            continue
        target = stmt.targets[0]
        if not (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "self"
        ):
            continue
        call = stmt.value
        if not isinstance(call, ast.Call):
            # Not a constructed layer at all (`self.scale = 0.5`). Skipped
            # rather than treated as opaque: if forward() actually uses it,
            # the parse fails later on the layers/order mismatch, and if it
            # does not, it is simply not part of the graph.
            continue
        if not (
            isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "nn"
        ):
            backbone = _backbone_layer(call) if backbone_known else None
            if backbone is not None:
                layers[target.attr] = backbone
                continue
            # A non-nn callable: a user's own module, or one from another
            # library. Opaque, not fatal.
            custom = _custom_layer(call)
            if custom is None:
                return None
            layers[target.attr] = custom
            continue
        layer_type = call.func.attr
        if layer_type not in LAYER_SPECS or layer_type in _NON_CONSTRUCTIBLE:
            # A real torch layer this IR has no spec for (nn.Conv3d), so its
            # parameters cannot be validated or re-rendered — but its place
            # in the chain is still known, which is the part worth drawing.
            custom = _custom_layer(call)
            if custom is None:
                return None
            layers[target.attr] = custom
            continue
        params = _literal_kwargs(call, layer_type)
        if params is None:
            # A supported layer whose arguments are computed rather than
            # literal (`nn.Linear(hidden, n_classes)`). The type is known
            # but its params are not, and a node with half its required
            # params would fail validation, so it is opaque too.
            custom = _custom_layer(call)
            if custom is None:
                return None
            layers[target.attr] = custom
            continue
        if layer_type in FORCE_BATCH_FIRST:
            # Codegen always adds this; it's an implementation detail of
            # this platform's tensor convention, not a real IR param.
            params.pop("batch_first", None)
        layers[target.attr] = (layer_type, params)
    return layers


# Types that exist in LAYER_SPECS but have no `nn.*` constructor of their
# own — a merge op rendered as a tensor expression, or the opaque node
# itself. Seeing `nn.Add(...)` in source therefore means something this
# parser does not model, not one of these.
_NON_CONSTRUCTIBLE = {
    "Add", "Concat", SLICE_LAYER_TYPE, CUSTOM_LAYER_TYPE, BACKBONE_LAYER_TYPE,
}


def _backbone_layer(call: ast.Call) -> tuple[str, dict[str, Any]] | None:
    if not (isinstance(call.func, ast.Name) and call.func.id == BACKBONE_LAYER_TYPE):
        return None
    params = _literal_kwargs(call, BACKBONE_LAYER_TYPE) or {}
    if params.get("name") not in list(BACKBONES) or type(params.get("trainable")) is not bool:
        return None
    return BACKBONE_LAYER_TYPE, params


def _custom_layer(call: ast.Call) -> tuple[str, dict[str, Any]] | None:
    """An opaque node for a call whose layer the IR cannot express.

    Records the callable exactly as written (`MyBlock`, `nn.Conv3d`,
    `blocks.Residual`) and none of its arguments. Returns None when even
    the name is not a plain dotted path — a call on a subscript or another
    call (`make_block()(...)`, `registry["x"](...)`) has no stable name to
    label a node with, and inventing one would misrepresent the source."""
    try:
        name = ast.unparse(call.func)
    except Exception:  # pragma: no cover - unparse is total for parsed trees
        return None
    if not CUSTOM_CLASS_NAME.fullmatch(name) or len(name) > 120:
        return None
    return (CUSTOM_LAYER_TYPE, {"class_name": name})


def _literal_kwargs(call: ast.Call, layer_type: str) -> dict[str, Any] | None:
    """Positional args map onto the spec's required list; all values literal."""
    spec = LAYER_SPECS[layer_type]
    params: dict[str, Any] = {}
    positional_names = spec.required + spec.optional
    if len(call.args) > len(positional_names):
        return None
    for i, arg in enumerate(call.args):
        value = _literal(arg)
        if value is _SENTINEL:
            return None
        params[positional_names[i]] = value
    for kw in call.keywords:
        if kw.arg is None:
            return None
        value = _literal(kw.value)
        if value is _SENTINEL:
            return None
        params[kw.arg] = value
    return params


_SENTINEL = object()


def _literal(node: ast.expr) -> Any:
    try:
        value = ast.literal_eval(node)
    except (ValueError, SyntaxError):
        return _SENTINEL
    if isinstance(value, tuple):
        return list(value)
    return value


def _parse_forward(cls: ast.ClassDef) -> list[str | dict[str, int]] | None:
    """The chain's steps in order: a layer id, or the params of a slice."""
    forward = _method(cls, "forward")
    if forward is None:
        return None
    order: list[str | dict[str, int]] = []
    for stmt in forward.body:
        if isinstance(stmt, ast.Return):
            value = stmt.value
            return order if isinstance(value, ast.Name) and value.id == "x" else None
        # x = self.<id>(x)
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1):
            return None
        target = stmt.targets[0]
        call = stmt.value
        sliced = _parse_slice(call)
        if sliced is not None and isinstance(target, ast.Name) and target.id == sliced[0] == "x":
            order.append(sliced[1])
            continue
        if not (
            isinstance(target, ast.Name)
            and target.id == "x"
            and isinstance(call, ast.Call)
            and len(call.args) == 1
            and isinstance(call.args[0], ast.Name)
            and call.args[0].id == "x"
            and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "self"
        ):
            return None
        order.append(call.func.attr)
    return None  # no return statement


def _method(cls: ast.ClassDef, name: str) -> ast.FunctionDef | None:
    for stmt in cls.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == name:
            return stmt
    return None


def _shape_from_first_node(nodes: list[LayerNode]) -> list[int] | None:
    """When there's no docstring hint, some first layers pin the input shape."""
    if not nodes:
        return None
    first = nodes[0]
    if first.type == "Linear":
        return [int(first.params["in_features"])]
    if first.type == "Embedding":
        return None  # sequence length unknowable from code alone
    return None  # Conv2d etc. need H/W from the docstring or the caller


def _shape_from_docstring(cls: ast.ClassDef) -> list[int] | None:
    doc = ast.get_docstring(cls)
    if not doc or "Input shape:" not in doc:
        return None
    import re

    match = re.search(r"Input shape: \(([\d,\s]+)\)", doc)
    if not match:
        return None
    return [int(x) for x in match.group(1).split(",") if x.strip()]
