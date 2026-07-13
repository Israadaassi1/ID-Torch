"""Export the OpenAPI schema for frontend codegen (root: pnpm gen:api)."""

import json
import pathlib
import sys

from studio_api.main import create_app

out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "../web/openapi.json")
out.write_text(json.dumps(create_app().openapi(), indent=1), encoding="utf-8")
print(f"wrote {out.resolve()}")
