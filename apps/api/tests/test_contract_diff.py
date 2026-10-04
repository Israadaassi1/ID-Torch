"""OpenAPI contract-diff (R1.7, NFR-8). Pure — small fixture schemas, no DB,
no live app."""

from typing import Any

from studio_api.contract_diff import (
    compute_contract_diff,
    diff_operations,
    diff_schema_fields,
)

BASE_SCHEMA: dict[str, Any] = {
    "paths": {
        "/api/v1/projects": {
            "get": {"summary": "List"},
            "post": {"summary": "Create"},
        },
        "/api/v1/projects/{id}": {
            "get": {"summary": "Get"},
            "delete": {"summary": "Delete"},
        },
    },
    "components": {
        "schemas": {
            "ProjectResponse": {
                "properties": {"id": {}, "name": {}, "description": {}},
                "required": ["id", "name"],
            }
        }
    },
}


class TestDiffOperations:
    def test_no_changes_is_empty(self) -> None:
        diff = diff_operations(BASE_SCHEMA, BASE_SCHEMA)
        assert diff.added == []
        assert diff.removed == []

    def test_detects_an_added_operation(self) -> None:
        new: dict[str, Any] = {
            "paths": {
                **BASE_SCHEMA["paths"],
                "/api/v1/projects/{id}/archive": {"post": {}},
            }
        }
        diff = diff_operations(BASE_SCHEMA, new)
        assert diff.added == ["POST /api/v1/projects/{id}/archive"]
        assert diff.removed == []

    def test_detects_a_removed_operation(self) -> None:
        new: dict[str, Any] = {
            "paths": {
                "/api/v1/projects": {"get": {}, "post": {}},
                "/api/v1/projects/{id}": {"get": {}},  # delete removed
            }
        }
        diff = diff_operations(BASE_SCHEMA, new)
        assert diff.removed == ["DELETE /api/v1/projects/{id}"]
        assert diff.added == []

    def test_a_removed_path_entirely_counts_as_removed_operations(self) -> None:
        new = {"paths": {"/api/v1/projects": BASE_SCHEMA["paths"]["/api/v1/projects"]}}
        diff = diff_operations(BASE_SCHEMA, new)
        assert set(diff.removed) == {"GET /api/v1/projects/{id}", "DELETE /api/v1/projects/{id}"}

    def test_ignores_non_http_method_keys_like_parameters(self) -> None:
        schema = {"paths": {"/x": {"get": {}, "parameters": [{"name": "q"}]}}}
        diff = diff_operations(schema, schema)
        assert diff.added == [] and diff.removed == []

    def test_empty_schemas_are_handled(self) -> None:
        diff = diff_operations({}, {})
        assert diff.added == [] and diff.removed == []


class TestDiffSchemaFields:
    def test_no_changes_is_empty(self) -> None:
        assert diff_schema_fields(BASE_SCHEMA, BASE_SCHEMA) == []

    def test_detects_a_removed_field(self) -> None:
        new: dict[str, Any] = {
            "components": {
                "schemas": {
                    "ProjectResponse": {
                        "properties": {"id": {}, "name": {}},  # description gone
                        "required": ["id", "name"],
                    }
                }
            }
        }
        changes = diff_schema_fields(BASE_SCHEMA, new)
        assert len(changes) == 1
        assert changes[0].schema_name == "ProjectResponse"
        assert changes[0].removed_fields == ["description"]
        assert changes[0].newly_required == []

    def test_detects_a_newly_required_field(self) -> None:
        new: dict[str, Any] = {
            "components": {
                "schemas": {
                    "ProjectResponse": {
                        "properties": {"id": {}, "name": {}, "description": {}},
                        "required": ["id", "name", "description"],
                    }
                }
            }
        }
        changes = diff_schema_fields(BASE_SCHEMA, new)
        assert changes[0].newly_required == ["description"]
        assert changes[0].removed_fields == []

    def test_a_field_becoming_optional_is_not_reported(self) -> None:
        new: dict[str, Any] = {
            "components": {
                "schemas": {
                    "ProjectResponse": {
                        "properties": {"id": {}, "name": {}, "description": {}},
                        "required": ["id"],  # name loosened to optional
                    }
                }
            }
        }
        assert diff_schema_fields(BASE_SCHEMA, new) == []

    def test_a_brand_new_schema_reports_no_changes_for_itself(self) -> None:
        new: dict[str, Any] = {
            "components": {
                "schemas": {
                    **BASE_SCHEMA["components"]["schemas"],
                    "NewThing": {"properties": {"x": {}}, "required": ["x"]},
                }
            }
        }
        # Only schemas present on both sides are comparable.
        assert diff_schema_fields(BASE_SCHEMA, new) == []

    def test_a_removed_schema_is_not_reported_here(self) -> None:
        # Whether a whole schema disappearing matters depends on whether any
        # operation still references it — out of scope for this module,
        # which only diffs fields on schemas present on both sides.
        assert diff_schema_fields(BASE_SCHEMA, {"components": {"schemas": {}}}) == []


class TestComputeContractDiff:
    def test_identical_schemas_are_not_breaking(self) -> None:
        diff = compute_contract_diff(BASE_SCHEMA, BASE_SCHEMA)
        assert diff.breaking is False

    def test_adding_things_only_is_not_breaking(self) -> None:
        new: dict[str, Any] = {
            "paths": {**BASE_SCHEMA["paths"], "/api/v1/new": {"get": {}}},
            "components": {
                "schemas": {
                    "ProjectResponse": {
                        "properties": {"id": {}, "name": {}, "description": {}, "slug": {}},
                        "required": ["id", "name"],
                    }
                }
            },
        }
        diff = compute_contract_diff(BASE_SCHEMA, new)
        assert diff.breaking is False
        assert diff.operations.added == ["GET /api/v1/new"]

    def test_a_removed_operation_is_breaking(self) -> None:
        new = {"paths": {"/api/v1/projects": BASE_SCHEMA["paths"]["/api/v1/projects"]}}
        diff = compute_contract_diff(BASE_SCHEMA, new)
        assert diff.breaking is True

    def test_a_removed_field_is_breaking(self) -> None:
        new: dict[str, Any] = {
            "paths": BASE_SCHEMA["paths"],
            "components": {
                "schemas": {
                    "ProjectResponse": {
                        "properties": {"id": {}, "name": {}},
                        "required": ["id", "name"],
                    }
                }
            },
        }
        diff = compute_contract_diff(BASE_SCHEMA, new)
        assert diff.breaking is True

    def test_a_newly_required_field_is_breaking(self) -> None:
        new: dict[str, Any] = {
            "paths": BASE_SCHEMA["paths"],
            "components": {
                "schemas": {
                    "ProjectResponse": {
                        "properties": {"id": {}, "name": {}, "description": {}},
                        "required": ["id", "name", "description"],
                    }
                }
            },
        }
        diff = compute_contract_diff(BASE_SCHEMA, new)
        assert diff.breaking is True
