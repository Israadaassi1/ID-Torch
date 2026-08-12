"""PyTorch code → IR (FR-5.4), AST-based.

Recognizes the shape codegen produces (and hand-written equivalents):
an nn.Module subclass whose __init__ assigns `self.<id> = nn.<Type>(...)`
and whose forward is a sequential `x = self.<id>(x)` chain.

Returns None for anything outside that shape — the caller treats the
model as custom code with an opaque diagram node (never an error).
"""

import ast
from typing import Any

from studio_ir.schema import FORCE_BATCH_FIRST, LAYER_SPECS, LayerNode, ModelIR


def parse_model_code(source: str, input_shape: list[int] | None = None) -> ModelIR | None:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None

    cls = _find_module_class(tree)
    if cls is None:
        return None

    layers = _parse_init(cls)
    order = _parse_forward(cls)
    if layers is None or order is None:
        return None
    if set(order) != set(layers) or len(order) != len(layers):
        return None  # forward doesn't use exactly the declared layers

    nodes: list[LayerNode] = []
    previous: str | None = None
    for layer_id in order:
        layer_type, params = layers[layer_id]
        nodes.append(
            LayerNode(
                id=layer_id,
                type=layer_type,
                params=params,
                inputs=[] if previous is None else [previous],
            )
        )
        previous = layer_id

    resolved_shape = input_shape or _shape_from_docstring(cls) or _shape_from_first_node(nodes)
    if resolved_shape is None:
        return None  # can't determine the input contract → treat as custom
    ir = ModelIR(
        name=cls.name,
        input_shape=resolved_shape,
        nodes=nodes,
        output=order[-1],
    )
    try:
        ir.validate_structure()
    except ValueError:
        return None
    return ir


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


def _parse_init(cls: ast.ClassDef) -> dict[str, tuple[str, dict[str, Any]]] | None:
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
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "nn"
        ):
            return None  # a non-nn assignment → custom module
        layer_type = call.func.attr
        if layer_type not in LAYER_SPECS:
            return None
        params = _literal_kwargs(call, layer_type)
        if params is None:
            return None
        if layer_type in FORCE_BATCH_FIRST:
            # Codegen always adds this; it's an implementation detail of
            # this platform's tensor convention, not a real IR param.
            params.pop("batch_first", None)
        layers[target.attr] = (layer_type, params)
    return layers or None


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


def _parse_forward(cls: ast.ClassDef) -> list[str] | None:
    forward = _method(cls, "forward")
    if forward is None:
        return None
    order: list[str] = []
    for stmt in forward.body:
        if isinstance(stmt, ast.Return):
            value = stmt.value
            return order if isinstance(value, ast.Name) and value.id == "x" else None
        # x = self.<id>(x)
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1):
            return None
        target = stmt.targets[0]
        call = stmt.value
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
