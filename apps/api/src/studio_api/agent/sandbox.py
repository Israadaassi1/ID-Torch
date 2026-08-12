"""Scratch execution for the `run_sandbox` agent tool
(docs/06-ai-agent-spec.md §5, docs/08-security.md §3).

Dev-mode seam: a subprocess with a scratch workspace, a hard timeout, and
credentials stripped from its environment — the same pattern used by
training (studio_api.training.executor) and codegen (studio_api.mlmodels.
codegen). Real network isolation and resource caps are a production/
container control (gVisor, no-network) that this dev environment does not
yet enforce — do not expose this tool beyond the current dev/test
deployment until that lands (docs/08-security.md risk register, P11.1).
"""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel

MAX_OUTPUT_CHARS = 4000
TIMEOUT_SECONDS = 10
# Server-side caps independent of the tool's JSON-schema description (which
# is only a hint to the model, not enforced) — matches the codebase's other
# content-bearing tools, e.g. write_code's 512 KiB per-file cap.
MAX_CODE_BYTES = 64 * 1024
MAX_INPUTS_BYTES = 256 * 1024

_PREAMBLE = "import json as _json\nINPUTS = _json.load(open('inputs.json', encoding='utf-8'))\n"


class SandboxRunResult(BaseModel):
    ok: bool
    stdout: str
    stderr: str
    timed_out: bool


def _inherited_env() -> dict[str, str]:
    blocked = ("KEY", "SECRET", "TOKEN", "PASSWORD")
    return {k: v for k, v in os.environ.items() if not any(b in k.upper() for b in blocked)}


def _run(code: str, inputs: dict[str, Any]) -> SandboxRunResult:
    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        (workspace / "inputs.json").write_text(json.dumps(inputs, default=str), encoding="utf-8")
        (workspace / "snippet.py").write_text(_PREAMBLE + code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "snippet.py"],
                cwd=str(workspace), capture_output=True, text=True,
                timeout=TIMEOUT_SECONDS, env=_inherited_env(),
            )
        except subprocess.TimeoutExpired as exc:
            return SandboxRunResult(
                ok=False,
                stdout=str(exc.stdout or "")[:MAX_OUTPUT_CHARS],
                stderr=str(exc.stderr or "")[:MAX_OUTPUT_CHARS],
                timed_out=True,
            )
        return SandboxRunResult(
            ok=proc.returncode == 0,
            stdout=proc.stdout[:MAX_OUTPUT_CHARS],
            stderr=proc.stderr[:MAX_OUTPUT_CHARS],
            timed_out=False,
        )


async def run_sandboxed(code: str, inputs: dict[str, Any]) -> SandboxRunResult:
    return await asyncio.to_thread(_run, code, inputs)
