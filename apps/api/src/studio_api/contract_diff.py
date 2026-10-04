"""OpenAPI contract-diff (R1.7, NFR-8).

Compares two OpenAPI schemas and classifies what changed as breaking or
safe, so CI can gate on an accidentally breaking API change instead of
relying on human review catching it in a diff of generated schema.d.ts
files. Pure — takes schema dicts, not a live app, so it's testable with
small fixtures (same reasoning as docs/api_reference.py's own docstring).

Breaking, by this module's definition:
- an existing path+method operation removed entirely
- an existing component schema field removed (a response consumer may
  have relied on it; a request sender's field is now silently dropped)
- an existing component schema field becoming newly required (an existing
  request sender who omitted it, legitimately, now fails validation)

Not breaking: a new operation, a new optional field, a field that stops
being required (loosening). This is intentionally a practical subset of
a full OpenAPI diff (no $ref resolution into nested/oneOf schemas) —
endpoint existence and component-schema shape are where this project's
actual breaking changes have happened."""

from typing import Any

from pydantic import BaseModel

_HTTP_METHODS = ("get", "post", "put", "patch", "delete")


def _operations(schema: dict[str, Any]) -> set[str]:
    ops: set[str] = set()
    for path, methods in (schema.get("paths") or {}).items():
        for method in methods:
            if method.lower() in _HTTP_METHODS:
                ops.add(f"{method.upper()} {path}")
    return ops


class OperationDiff(BaseModel):
    added: list[str]
    removed: list[str]


def diff_operations(old: dict[str, Any], new: dict[str, Any]) -> OperationDiff:
    old_ops, new_ops = _operations(old), _operations(new)
    return OperationDiff(added=sorted(new_ops - old_ops), removed=sorted(old_ops - new_ops))


class SchemaFieldChange(BaseModel):
    schema_name: str
    newly_required: list[str]
    removed_fields: list[str]


def diff_schema_fields(old: dict[str, Any], new: dict[str, Any]) -> list[SchemaFieldChange]:
    old_schemas = (old.get("components") or {}).get("schemas") or {}
    new_schemas = (new.get("components") or {}).get("schemas") or {}
    changes: list[SchemaFieldChange] = []
    for name in sorted(set(old_schemas) & set(new_schemas)):
        old_entry, new_entry = old_schemas[name], new_schemas[name]
        old_required = set(old_entry.get("required") or [])
        new_required = set(new_entry.get("required") or [])
        old_props = set((old_entry.get("properties") or {}).keys())
        new_props = set((new_entry.get("properties") or {}).keys())
        newly_required = sorted(new_required - old_required)
        removed_fields = sorted(old_props - new_props)
        if newly_required or removed_fields:
            changes.append(
                SchemaFieldChange(
                    schema_name=name, newly_required=newly_required, removed_fields=removed_fields
                )
            )
    return changes


class ContractDiff(BaseModel):
    operations: OperationDiff
    schema_changes: list[SchemaFieldChange]
    breaking: bool


def compute_contract_diff(old: dict[str, Any], new: dict[str, Any]) -> ContractDiff:
    operations = diff_operations(old, new)
    schema_changes = diff_schema_fields(old, new)
    breaking = bool(operations.removed) or bool(schema_changes)
    return ContractDiff(operations=operations, schema_changes=schema_changes, breaking=breaking)
