"""Per-endpoint OpenAPI docs (R3.5, FR-13.3/13.4).

Each deployed endpoint has its own request/response shape, fixed at build
time by `build.signature` (input_shape/output_shape/dtype — the same data
`GET /endpoints/{slug}/metadata` already returns), so a generic "here's the
whole app's API" doc (the main `/api/v1/openapi.json`) is the wrong
document for someone integrating against one specific model. This renders
a minimal, valid OpenAPI 3.0.3 document scoped to exactly that one
endpoint's `/predict` call, suitable for feeding into Swagger UI or an
OpenAPI client generator.
"""

from typing import Any


def _item_type(dtype: str) -> str:
    return "integer" if dtype == "long" else "number"


def build_endpoint_openapi(
    slug: str, signature: dict[str, Any] | None, server_url: str
) -> dict[str, Any]:
    signature = signature or {}
    input_shape = signature.get("input_shape") or []
    output_shape = signature.get("output_shape") or []
    dtype = signature.get("dtype", "float32")
    item_type = _item_type(dtype)
    predict_path = f"/api/v1/endpoints/{slug}/predict"

    sample_schema: dict[str, Any] = {
        "type": "array",
        "items": {"type": item_type},
        "description": f"One flattened sample, shape {input_shape}.",
    }
    if len(input_shape) > 2:  # an image: nested, not flattened
        nested: dict[str, Any] = {"type": item_type}
        for _ in input_shape:
            nested = {"type": "array", "items": nested}
        sample_schema = {**nested, "description": f"One sample, shape {input_shape}."}

    return {
        "openapi": "3.0.3",
        "info": {
            "title": f"{slug} prediction endpoint",
            "version": "1",
            "description": (
                f"Generated from this deployment's build signature — input shape "
                f"{input_shape}, output shape {output_shape}, dtype {dtype!r}."
            ),
        },
        "servers": [{"url": server_url}],
        "paths": {
            predict_path: {
                "post": {
                    "summary": "Run a prediction",
                    "operationId": "predict",
                    "security": [{"EndpointKey": []}],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["inputs"],
                                    "properties": {
                                        "inputs": {
                                            "oneOf": [sample_schema, {
                                                "type": "array",
                                                "items": sample_schema,
                                                "description": "A batch of samples.",
                                            }],
                                        },
                                    },
                                }
                            }
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Prediction result",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "object",
                                        "properties": {
                                            "output": {
                                                "type": "array",
                                                "description": (
                                                    f"Raw output, shape {output_shape} "
                                                    "per sample."
                                                ),
                                            },
                                            "argmax": {
                                                "type": "array",
                                                "nullable": True,
                                                "description": (
                                                    "Per-sample argmax class index, "
                                                    "when the output is a class distribution."
                                                ),
                                            },
                                            "probabilities": {
                                                "type": "array",
                                                "description": "Softmax probabilities per sample.",
                                            },
                                        },
                                    }
                                }
                            },
                        },
                        "401": {"description": "Missing or invalid X-Endpoint-Key"},
                        "429": {"description": "This endpoint's rate limit was exceeded"},
                        "500": {
                            "description": (
                                "The model failed, or did not answer in time "
                                "(`sandbox.timeout`)."
                            ),
                        },
                        "503": {
                            "description": (
                                "Endpoint is not currently healthy, or no model server is "
                                "available (`sandbox.unavailable`). Try again shortly."
                            ),
                        },
                    },
                }
            }
        },
        "components": {
            "securitySchemes": {
                "EndpointKey": {"type": "apiKey", "in": "header", "name": "X-Endpoint-Key"},
            }
        },
    }
