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


def _clip(text: str) -> str:
    """The start of the output, or, when `run` has already cut off its start,
    the line saying so and the end of it."""
    if not text.startswith(sandbox_runner.OUTPUT_CUT):
        return text[:MAX_OUTPUT_CHARS]
    marker, _, rest = text.partition("\n")
    return f"{marker}\n{rest[-(MAX_OUTPUT_CHARS - len(marker) - 1):]}"


def _run(code: str, inputs: dict[str, Any]) -> SandboxRunResult:
    with sandbox_runner.workspace() as workspace:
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
                stdout=_clip(str(exc.stdout or "")),
                stderr=_clip(str(exc.stderr or "")),
                timed_out=True,
            )
        return SandboxRunResult(
            ok=proc.returncode == 0,
            stdout=_clip(proc.stdout),
            stderr=_clip(proc.stderr),
            timed_out=False,
        )


async def run_sandboxed(code: str, inputs: dict[str, Any]) -> SandboxRunResult:
    return await asyncio.to_thread(_run, code, inputs)
