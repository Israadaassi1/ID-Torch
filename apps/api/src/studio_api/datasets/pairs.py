"""Which two columns of a table are the text in and the text out (seq2seq).

Read from the columns the version already records: such a CSV stays an
ordinary table, usable for whatever it was usable for.
"""

from typing import Any

SOURCE_NAMES = ("source", "src", "source_text", "input_text")
TARGET_NAMES = ("target", "tgt", "target_text", "output_text")


def pair_columns(
    schema_info: dict[str, Any] | None, label_column: str = "label"
) -> tuple[str, str] | None:
    """(source, target), or None if this is not such a table. Columns recorded
    as numbers or booleans are not text.

    A run's `label_column` names the target when it is set to something else
    than its default; with two columns, the other one can then be the source."""
    info = schema_info or {}
    if info.get("kind") != "tabular":
        return None
    listed = info.get("columns") or []
    columns = [str(c.get("name")) for c in listed]
    not_text = {
        str(c.get("name")) for c in listed
        if str(c.get("dtype", "")).startswith(("int", "uint", "float", "bool"))
    }
    by_name = {name.strip().lower(): name for name in columns}

    def first(names: tuple[str, ...], besides: str | None = None) -> str | None:
        return next((by_name[n] for n in names if n in by_name and by_name[n] != besides), None)

    named = label_column != "label" and label_column in columns
    if named:
        target: str | None = label_column
    else:
        target = first(TARGET_NAMES) or ("label" if "label" in columns else None)
    if target is None:
        return None
    source = first(SOURCE_NAMES, besides=target)
    # Only when the run named the target: by default a table of one feature and
    # a "label" is not a pair of texts.
    if source is None and len(columns) == 2 and named:
        source = next((c for c in columns if c != target), None)
    if source is None or {source, target} & not_text:
        return None
    return source, target
