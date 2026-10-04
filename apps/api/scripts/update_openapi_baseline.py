"""Regenerate the OpenAPI contract-diff baseline (R1.7). Run this as part of
any PR that intentionally changes the API, so check_openapi_contract.py's
gate compares against the new, reviewed shape rather than failing forever."""

import json
import pathlib

from studio_api.main import create_app

BASELINE_PATH = pathlib.Path(__file__).parent.parent / "openapi-baseline.json"

BASELINE_PATH.write_text(
    json.dumps(create_app().openapi(), indent=1, sort_keys=True) + "\n", encoding="utf-8"
)
print(f"wrote {BASELINE_PATH.resolve()}")
