"""Scratch execution for the `run_sandbox` agent tool
(docs/06-ai-agent-spec.md §5, docs/08-security.md §3).

A subprocess with a scratch workspace, a hard timeout, and credentials
stripped from its environment — the same pattern used by training
(studio_api.training.executor) and codegen (studio_api.mlmodels.codegen).
Network isolation and resource caps come from `sandbox_runner.resolve_launch`
when `STUDIO_SANDBOX_MODE=container` (R1.1); in the default "subprocess"
mode neither is enforced, so do not expose this tool beyond the current
dev/test deployment until an operator has actually switched that on
(docs/08-security.md risk register, P11.1).
"""

import asyncio
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from studio_api import sandbox_runner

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


def _run(code: str, inputs: dict[str, Any]) -> SandboxRunResult:
    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        (workspace / "inputs.json").write_text(json.dumps(inputs, default=str), encoding="utf-8")
        (workspace / "snippet.py").write_text(_PREAMBLE + code, encoding="utf-8")
        try:
            launch = sandbox_runner.resolve_launch(workspace, [sys.executable, "snippet.py"])
            proc = sandbox_runner.run(launch, timeout=TIMEOUT_SECONDS)
        except sandbox_runner.SandboxUnavailable as exc:
            return SandboxRunResult(ok=False, stdout="", stderr=str(exc), timed_out=False)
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
