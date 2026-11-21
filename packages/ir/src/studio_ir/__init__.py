"""Canonical model IR (docs/01-srs.md FR-5.4, docs/02-architecture.md ADR-4).

The IR is the single source of truth for a model's architecture; the
code editor, visual builder, and natural-language edits all read and
write this representation.
"""

from studio_ir.codegen import render_model_code
from studio_ir.cost import CostReport, NodeCost, build_cost_report
from studio_ir.parse import parse_model_code
from studio_ir.schema import IrValidationError, LayerNode, ModelIR
from studio_ir.shapes import ShapeError, build_shape_report

__all__ = [
    "CostReport",
    "IrValidationError",
    "LayerNode",
    "ModelIR",
    "NodeCost",
    "ShapeError",
    "build_cost_report",
    "build_shape_report",
    "parse_model_code",
    "render_model_code",
]
