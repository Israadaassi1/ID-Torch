"""API reference doc generation (FR-15.1, R6.5): rendering an OpenAPI schema
to markdown. Pure — a hand-built schema fixture, no FastAPI app needed."""

from studio_api.docs.api_reference import render_openapi_markdown

SCHEMA = {
    "info": {"title": "PyTorch Studio AI", "version": "1.0"},
    "paths": {
        "/api/v1/projects/{project_id}/runs": {
            "get": {
                "tags": ["runs"],
                "summary": "List runs",
                "parameters": [{"name": "project_id", "in": "path"}],
            },
            "post": {
                "tags": ["runs"],
                "summary": "Create a run",
                "parameters": [{"name": "project_id", "in": "path"}],
            },
        },
        "/api/v1/runs/{run_id}": {
            "get": {
                "tags": ["runs"],
                "summary": "Get a run",
                "parameters": [{"name": "run_id", "in": "path"}],
            },
        },
        "/api/v1/datasets": {
            "get": {
                "tags": ["datasets"],
                "summary": "List datasets",
                "parameters": [{"name": "modality", "in": "query"}],
            },
        },
    },
}


class TestRenderOpenapiMarkdown:
    def test_titles_the_document_from_info(self) -> None:
        md = render_openapi_markdown(SCHEMA)
        assert md.startswith("# PyTorch Studio AI — API Reference\n")
        assert "Version `1.0`." in md

    def test_groups_endpoints_by_tag_as_headings(self) -> None:
        md = render_openapi_markdown(SCHEMA)
        assert "## Runs" in md
        assert "## Datasets" in md
        # Runs comes before Datasets alphabetically among headings, but tags
        # are sorted independently — assert the headings exist, not order.

    def test_lists_method_and_path_for_every_operation(self) -> None:
        md = render_openapi_markdown(SCHEMA)
        assert "### `GET /api/v1/projects/{project_id}/runs`" in md
        assert "### `POST /api/v1/projects/{project_id}/runs`" in md
        assert "### `GET /api/v1/runs/{run_id}`" in md
        assert "### `GET /api/v1/datasets`" in md

    def test_includes_the_summary(self) -> None:
        md = render_openapi_markdown(SCHEMA)
        assert "List runs" in md
        assert "Create a run" in md

    def test_lists_path_and_query_params_separately(self) -> None:
        md = render_openapi_markdown(SCHEMA)
        assert "**Path params:** `run_id`" in md
        assert "**Query params:** `modality`" in md

    def test_ignores_non_http_method_keys_like_a_shared_parameters_block(self) -> None:
        schema = {
            "info": {"title": "X"},
            "paths": {"/x": {"parameters": [{"name": "shared"}], "get": {"tags": ["x"]}}},
        }
        md = render_openapi_markdown(schema)
        # Exactly one operation heading for /x — "parameters" isn't an HTTP
        # method and must not itself become an "### `PARAMETERS /x`" entry.
        assert md.count("### `") == 1
        assert "### `GET /x`" in md

    def test_untagged_operations_get_their_own_section(self) -> None:
        schema = {"info": {"title": "X"}, "paths": {"/x": {"get": {}}}}
        md = render_openapi_markdown(schema)
        assert "## Untagged" in md
        assert "### `GET /x`" in md

    def test_no_paths_still_produces_a_valid_document(self) -> None:
        md = render_openapi_markdown({"info": {"title": "Empty API"}, "paths": {}})
        assert md.startswith("# Empty API — API Reference\n")
        assert "_No endpoints found._" in md

    def test_missing_info_falls_back_to_a_generic_title(self) -> None:
        md = render_openapi_markdown({"paths": {}})
        assert md.startswith("# API — API Reference\n")

    def test_output_ends_with_exactly_one_trailing_newline(self) -> None:
        md = render_openapi_markdown(SCHEMA)
        assert md.endswith("\n")
        assert not md.endswith("\n\n")
