"""Architecture diagram generation (FR-15.1, R6.5).

Deterministic, never the LLM: the IR already fully determines a model's
architecture, so a written description would only be a lossy paraphrase of
structure that's already exact. Renders each model's current IR (packages/
ir's studio_ir.schema.ModelIR, passed here as a plain dict) as a Mermaid
flowchart, fenced for direct embedding in a markdown document. Pure — plain
dicts in, a markdown string out — so it's testable with small fixtures and
never needs a DB or the IR package itself as a dependency."""

from typing import Any

_LABELERS = {
    "Linear": lambda p: f"Linear({p.get('in_features')}→{p.get('out_features')})",
    "Conv2d": lambda p: f"Conv2d({p.get('in_channels')}→{p.get('out_channels')}, "
    f"k={p.get('kernel_size')})",
    "BatchNorm1d": lambda p: f"BatchNorm1d({p.get('num_features')})",
    "BatchNorm2d": lambda p: f"BatchNorm2d({p.get('num_features')})",
    "LayerNorm": lambda p: f"LayerNorm({p.get('normalized_shape')})",
    "Embedding": lambda p: f"Embedding({p.get('num_embeddings')}→{p.get('embedding_dim')})",
    "LSTM": lambda p: f"LSTM({p.get('input_size')}→{p.get('hidden_size')})",
    "GRU": lambda p: f"GRU({p.get('input_size')}→{p.get('hidden_size')})",
    "MultiheadAttention": lambda p: f"MultiheadAttention(d={p.get('embed_dim')}, "
    f"heads={p.get('num_heads')})",
    "Dropout": lambda p: f"Dropout(p={p['p']})" if "p" in p else "Dropout",
    "MaxPool2d": lambda p: f"MaxPool2d(k={p.get('kernel_size')})",
    "AvgPool2d": lambda p: f"AvgPool2d(k={p.get('kernel_size')})",
    "AdaptiveAvgPool2d": lambda p: f"AdaptiveAvgPool2d({p.get('output_size')})",
}


def layer_label(node: dict[str, Any]) -> str:
    """A short, readable node label: the layer type plus its most
    identifying parameter(s) — falls back to the bare type name for layers
    with no parameters worth surfacing (ReLU, Flatten, ...) or one this
    module hasn't specifically learned to label yet."""
    layer_type = node.get("type", "?")
    labeler = _LABELERS.get(layer_type)
    label = labeler(node.get("params") or {}) if labeler else layer_type
    return label.replace('"', "'")  # keep the label safe inside Mermaid's "..." quoting


def render_architecture_mermaid(ir: dict[str, Any]) -> str:
    """One model's IR as a fenced ```mermaid flowchart block."""
    nodes = ir.get("nodes") or []
    input_shape = list(ir.get("input_shape") or [])
    output = ir.get("output")

    lines = ["```mermaid", "flowchart TD", f'    input(["Input {input_shape}"])']
    for node in nodes:
        node_id = node["id"]
        label = layer_label(node)
        shape = f'(["{label}"])' if node_id == output else f'["{label}"]'
        lines.append(f"    {node_id}{shape}")
        sources = node.get("inputs") or []
        if not sources:
            lines.append(f"    input --> {node_id}")
        else:
            for source in sources:
                lines.append(f"    {source} --> {node_id}")
    lines.append("```")
    return "\n".join(lines)


def render_architecture_markdown(
    project_name: str, models: list[tuple[str, dict[str, Any]]]
) -> str:
    """One document, one section per model that currently has an IR — a
    custom/code-only model has none and is simply skipped: there is no
    structure to diagram for code the platform didn't generate."""
    lines = [f"# {project_name} — Architecture", ""]
    if not models:
        lines.append("_No models with a diagrammable architecture yet._")
        return "\n".join(lines).rstrip() + "\n"
    for name, ir in models:
        lines += [f"## {name}", "", render_architecture_mermaid(ir), ""]
    return "\n".join(lines).rstrip() + "\n"
