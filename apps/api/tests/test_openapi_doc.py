"""Per-endpoint OpenAPI doc generation (R3.5, deploy/openapi_doc.py) — pure,
no DB needed."""

from studio_api.deploy.openapi_doc import build_endpoint_openapi


def test_builds_a_valid_minimal_openapi_document() -> None:
    doc = build_endpoint_openapi(
        "mnist-classifier",
        {"input_shape": [1, 28, 28], "output_shape": [10], "dtype": "float32"},
        "https://api.example.com",
    )
    assert doc["openapi"] == "3.0.3"
    assert doc["servers"] == [{"url": "https://api.example.com"}]
    path = doc["paths"]["/api/v1/endpoints/mnist-classifier/predict"]["post"]
    assert path["security"] == [{"EndpointKey": []}]
    assert "401" in path["responses"] and "429" in path["responses"]


def test_describes_the_real_shapes_in_the_doc_text() -> None:
    doc = build_endpoint_openapi(
        "my-model", {"input_shape": [4], "output_shape": [3], "dtype": "float32"}, "https://x",
    )
    assert "[4]" in doc["info"]["description"]
    assert "[3]" in doc["info"]["description"]


def test_token_input_models_use_integer_item_type() -> None:
    doc = build_endpoint_openapi(
        "text-model", {"input_shape": [32], "output_shape": [2], "dtype": "long"}, "https://x",
    )
    request_schema = doc["paths"]["/api/v1/endpoints/text-model/predict"]["post"][
        "requestBody"
    ]["content"]["application/json"]["schema"]
    sample_schema = request_schema["properties"]["inputs"]["oneOf"][0]
    assert sample_schema["items"]["type"] == "integer"


def test_float_models_use_number_item_type() -> None:
    doc = build_endpoint_openapi(
        "tabular-model", {"input_shape": [4], "output_shape": [2], "dtype": "float32"}, "https://x",
    )
    request_schema = doc["paths"]["/api/v1/endpoints/tabular-model/predict"]["post"][
        "requestBody"
    ]["content"]["application/json"]["schema"]
    sample_schema = request_schema["properties"]["inputs"]["oneOf"][0]
    assert sample_schema["items"]["type"] == "number"


def test_tolerates_a_missing_signature() -> None:
    """A build whose signature couldn't be inferred (registry/service.py's
    _infer_signature returns None for a run with no shape_report) must
    still produce a valid, if vague, document — never crash the endpoint."""
    doc = build_endpoint_openapi("some-slug", None, "https://x")
    assert doc["openapi"] == "3.0.3"
    path = doc["paths"]["/api/v1/endpoints/some-slug/predict"]["post"]
    assert path["requestBody"]["required"] is True


def test_the_slug_is_woven_into_the_actual_request_path() -> None:
    doc = build_endpoint_openapi("my-custom-slug", {}, "https://x")
    assert "/api/v1/endpoints/my-custom-slug/predict" in doc["paths"]
