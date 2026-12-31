"""Architecture diagram generation (FR-15.1, R6.5). Pure — no DB, no LLM."""

from studio_api.docs.architecture_diagram import (
    layer_label,
    render_architecture_markdown,
    render_architecture_mermaid,
)

SIMPLE_MLP_IR = {
    "name": "Net",
    "input_shape": [784],
    "output": "fc2",
    "nodes": [
        {"id": "fc1", "type": "Linear", "params": {"in_features": 784, "out_features": 128}},
        {"id": "relu1", "type": "ReLU", "params": {}, "inputs": ["fc1"]},
        {
            "id": "fc2",
            "type": "Linear",
            "params": {"in_features": 128, "out_features": 10},
            "inputs": ["relu1"],
        },
    ],
}


class TestLabel:
    def test_linear_shows_in_and_out_features(self) -> None:
        node = {"type": "Linear", "params": {"in_features": 784, "out_features": 128}}
        assert layer_label(node) == "Linear(784→128)"

    def test_conv2d_shows_channels_and_kernel(self) -> None:
        node = {
            "type": "Conv2d",
            "params": {"in_channels": 3, "out_channels": 16, "kernel_size": 3},
        }
        assert layer_label(node) == "Conv2d(3→16, k=3)"

    def test_dropout_shows_p_when_set(self) -> None:
        assert layer_label({"type": "Dropout", "params": {"p": 0.5}}) == "Dropout(p=0.5)"

    def test_dropout_without_p_falls_back_to_bare_type(self) -> None:
        assert layer_label({"type": "Dropout", "params": {}}) == "Dropout"

    def test_unlabeled_layer_types_fall_back_to_the_bare_type_name(self) -> None:
        assert layer_label({"type": "ReLU", "params": {}}) == "ReLU"
        assert layer_label({"type": "Flatten", "params": {}}) == "Flatten"

    def test_a_quote_in_a_label_is_sanitized_for_mermaid_quoting(self) -> None:
        node = {"type": "LayerNorm", "params": {"normalized_shape": '1"2'}}
        assert '"' not in layer_label(node)


class TestRenderArchitectureMermaid:
    def test_renders_a_fenced_mermaid_block(self) -> None:
        out = render_architecture_mermaid(SIMPLE_MLP_IR)
        assert out.startswith("```mermaid\nflowchart TD\n")
        assert out.endswith("```")

    def test_the_first_node_connects_from_the_synthetic_input(self) -> None:
        out = render_architecture_mermaid(SIMPLE_MLP_IR)
        assert 'input(["Input [784]"])' in out
        assert "input --> fc1" in out

    def test_later_nodes_connect_from_their_declared_inputs(self) -> None:
        out = render_architecture_mermaid(SIMPLE_MLP_IR)
        assert "fc1 --> relu1" in out
        assert "relu1 --> fc2" in out

    def test_the_output_node_uses_the_stadium_shape(self) -> None:
        out = render_architecture_mermaid(SIMPLE_MLP_IR)
        assert 'fc2(["Linear(128→10)"])' in out
        # A non-output node uses the plain rectangle shape, not the stadium.
        assert 'fc1["Linear(784→128)"]' in out

    def test_a_node_with_multiple_inputs_gets_an_edge_from_each(self) -> None:
        ir = {
            "input_shape": [4],
            "output": "merge",
            "nodes": [
                {"id": "a", "type": "Linear", "params": {}, "inputs": []},
                {"id": "b", "type": "Linear", "params": {}, "inputs": []},
                {"id": "merge", "type": "Linear", "params": {}, "inputs": ["a", "b"]},
            ],
        }
        out = render_architecture_mermaid(ir)
        assert "a --> merge" in out
        assert "b --> merge" in out


class TestRenderArchitectureMarkdown:
    def test_one_section_per_model(self) -> None:
        out = render_architecture_markdown("Vision", [("Net", SIMPLE_MLP_IR)])
        assert "# Vision — Architecture" in out
        assert "## Net" in out
        assert "```mermaid" in out

    def test_multiple_models_each_get_their_own_section(self) -> None:
        out = render_architecture_markdown(
            "Vision", [("Net A", SIMPLE_MLP_IR), ("Net B", SIMPLE_MLP_IR)]
        )
        assert "## Net A" in out
        assert "## Net B" in out
        assert out.count("```mermaid") == 2

    def test_no_diagrammable_models_gets_an_honest_fallback(self) -> None:
        out = render_architecture_markdown("Vision", [])
        assert "_No models with a diagrammable architecture yet._" in out
        assert "```mermaid" not in out
