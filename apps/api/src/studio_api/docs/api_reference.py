"""API reference document generation (FR-15.1, R6.5).

Unlike the other four document kinds, this one is never handed to the LLM:
an API listing should be exactly what the app actually serves, not a
paraphrase of it, so it is rendered straight from the running app's own
OpenAPI schema. Pure — takes the schema dict, not the app, so it's testable
with a small fixture and never needs a real FastAPI instance."""

from typing import Any

_HTTP_METHODS = ("get", "post", "put", "patch", "delete")


def render_openapi_markdown(schema: dict[str, Any]) -> str:
    info = schema.get("info") or {}
    title = info.get("title") or "API"
    version = info.get("version")

    lines: list[str] = [f"# {title} — API Reference", ""]
    if version:
        lines += [f"Version `{version}`.", ""]

    by_tag: dict[str, list[tuple[str, str, dict[str, Any]]]] = {}
    for path, methods in (schema.get("paths") or {}).items():
        for method, op in methods.items():
            if method.lower() not in _HTTP_METHODS:
                continue
            for tag in op.get("tags") or ["untagged"]:
                by_tag.setdefault(tag, []).append((method.upper(), path, op))

    if not by_tag:
        lines.append("_No endpoints found._")
        return "\n".join(lines).rstrip() + "\n"

    for tag in sorted(by_tag):
        lines += [f"## {tag.replace('_', ' ').title()}", ""]
        for method, path, op in sorted(by_tag[tag], key=lambda entry: (entry[1], entry[0])):
            lines.append(f"### `{method} {path}`")
            summary = op.get("summary") or op.get("description")
            if summary:
                lines += ["", summary.strip().splitlines()[0]]

            params = op.get("parameters") or []
            path_params = [p["name"] for p in params if p.get("in") == "path"]
            query_params = [p["name"] for p in params if p.get("in") == "query"]
            if path_params:
                lines += ["", "**Path params:** " + ", ".join(f"`{p}`" for p in path_params)]
            if query_params:
                lines += ["", "**Query params:** " + ", ".join(f"`{p}`" for p in query_params)]
            lines.append("")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"
