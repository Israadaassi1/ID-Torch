"""OpenAPI contract-diff CI gate (R1.7, NFR-8).

Fails (exit 1) if the app's current OpenAPI schema breaks the committed
baseline (openapi-baseline.json) — an endpoint or a response/request field
removed, or a field newly required. A PR that intentionally changes the
contract updates the baseline as part of that same PR (steps in CLAUDE.md,
"Schema and contract"); a baseline that moves without anyone having
looked at the diff defeats the point of the gate.
"""

import json
import pathlib

from studio_api.contract_diff import compute_contract_diff
from studio_api.main import create_app

BASELINE_PATH = pathlib.Path(__file__).parent.parent / "openapi-baseline.json"


def main() -> int:
    if not BASELINE_PATH.exists():
        print(f"No baseline at {BASELINE_PATH} yet — run update_openapi_baseline.py first.")
        return 1

    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    current = create_app().openapi()
    diff = compute_contract_diff(baseline, current)

    if diff.operations.added:
        print("Added operations:")
        for op in diff.operations.added:
            print(f"  + {op}")
    if diff.operations.removed:
        print("Removed operations (BREAKING):")
        for op in diff.operations.removed:
            print(f"  - {op}")
    for change in diff.schema_changes:
        if change.newly_required:
            print(f"  {change.schema_name}: newly required (BREAKING): {change.newly_required}")
        if change.removed_fields:
            print(f"  {change.schema_name}: removed fields (BREAKING): {change.removed_fields}")

    if diff.breaking:
        print(
            "\nBreaking API change(s) detected against openapi-baseline.json.\n"
            "If intentional, update the baseline as part of this PR, following\n"
            '"Schema and contract" in CLAUDE.md (export the schema, then copy it).'
        )
        return 1

    print("\nNo breaking changes against the committed baseline.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
