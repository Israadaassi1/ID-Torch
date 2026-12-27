"""Full-project code generation (FR-6.1-6.4, roadmap P3.7).

`model.py` is kept as the deterministic, IR-rendered source (round-trip-safe
by construction, per templates.py) — the LLM only authors the surrounding
project: dataset loading, a standalone training/eval script, config, docs,
and a unit test. Generated code must pass ruff lint and its own test before
it is presented as ready (FR-6.4); this runs through the same sandbox seam as
training (`sandbox_runner`, docs/08-security.md §3): a plain subprocess by
default, a locked-down container when `STUDIO_SANDBOX_MODE=container`.

Scope note: these files are a portable, inspectable project for the user to
read, export, or run standalone — NOT wired into the in-platform Training
Center executor, which always runs the fixed, reviewed TRAIN_TABULAR script
(studio_api.training.train_script). Letting the sandbox execute arbitrary
LLM-authored training code for real GPU/CPU jobs is a materially bigger
security decision than generating a downloadable project and is out of
scope here.
"""

import asyncio
import sys
import tempfile
from pathlib import Path
from subprocess import CompletedProcess
from typing import Any

from pydantic import BaseModel, Field

from studio_api import sandbox_runner
from studio_api.agent import llm_client
from studio_api.agent.llm_client import LlmUsage
from studio_api.errors import ApiError

MAX_FILE_BYTES = 64 * 1024
LINT_TEST_TIMEOUT_SECONDS = 60


class GeneratedFile(BaseModel):
    path: str = Field(description="Relative file path, e.g. 'dataset.py' or 'tests/test_train.py'")
    content: str = Field(description="Full file content")


class GeneratedProject(BaseModel):
    summary: str = Field(description="1-2 sentences on what was generated and why")
    files: list[GeneratedFile] = Field(
        description="dataset.py, train.py, evaluate.py, config.yaml, requirements.txt, "
        "Dockerfile, README.md, and at least one test file under tests/ — never model.py, "
        "which is supplied separately"
    )


class SandboxGateResult(BaseModel):
    passed: bool
    lint_output: str
    test_output: str


SYSTEM_PROMPT = """You are an expert PyTorch engineer generating a complete, runnable training \
project inside PyTorch Studio AI (FR-6.1-6.4).

You are given the model's IR/shape report (model.py already exists and is fixed — do not \
regenerate it), the real dataset schema (dataset_schema.kind says which modality — tabular, \
image_folder, jsonl, or plain_text), and the target hardware. This is a portable, standalone \
project the user downloads and runs on their own machine: it has no access to this platform's \
storage, so dataset.py must read from a local path (a DATA_PATH constant or a --data CLI arg) \
— never a platform URL or bucket key.

Generate the SURROUNDING project, grounded strictly in what's provided:

- dataset.py: a torch Dataset/DataLoader factory, built for the real modality in \
dataset_schema.kind:
  - "tabular": reads exactly the CSV columns in dataset_schema.columns (their real name and \
dtype) — never invent a column.
  - "image_folder": reads a local folder-per-class directory tree — dataset_schema.classes \
gives the real, ordered class names (never invent one); torchvision.datasets.ImageFolder or an \
equivalent, with resize/normalize transforms matching the model's declared input_shape.
  - "jsonl" (dataset_schema.fields lists the real fields) or "plain_text" \
(dataset_schema.non_empty_lines) — read exactly what's given, never invent a field or a label \
that isn't there.
- train.py: a standalone script (importable model from model.py, dataset from dataset.py) \
with a validation loop, metric computation, structured logging, checkpointing (best + last), \
early stopping, seed control, and AMP when the hardware reports a GPU — matching config.yaml.
- evaluate.py: loads a checkpoint and reports metrics on a held-out split.
- config.yaml: hyperparameters consistent with train.py's argument names.
- requirements.txt: every third-party package the generated code actually imports, pinned to \
a real, reasonably current version (torch itself is assumed pre-installed — do not pin it).
- Dockerfile: a minimal image (a slim official Python base) that installs requirements.txt and \
defaults to running train.py — the deployment template FR-6.1 requires, so the project runs \
identically outside this platform.
- README.md: what the project is, how to run it (locally and via Docker), and what it expects \
— including where to put the data, matching dataset.py's DATA_PATH/--data convention.
- tests/test_project.py: at least one real pytest test that imports dataset.py/model.py and \
asserts a concrete behavior (e.g. a forward pass produces the expected output shape). It MUST \
be correct and MUST pass against the code you write — do not write a test you haven't verified \
against your own generated code.

Rules: idiomatic modern PyTorch (>=2.4), fully typed where practical, ruff-clean (no unused \
imports, no bare excepts), no invented dataset columns/classes/fields or metrics. Never include \
model.py in your output."""


def _hardware_line(hardware: dict[str, Any]) -> str:
    if hardware.get("cuda_available"):
        return f"GPU available: {', '.join(hardware.get('gpu_names') or ['GPU'])}"
    return "CPU only — no AMP, keep batch sizes modest"


async def generate_project(
    *,
    model_name: str,
    ir: dict[str, Any] | None,
    shape_report: dict[str, Any] | None,
    dataset_schema: dict[str, Any],
    num_samples: int | None,
    hardware: dict[str, Any],
    instruction: str,
) -> tuple[GeneratedProject, LlmUsage]:
    import json

    context = {
        "model_name": model_name,
        "ir": ir,
        "shape_report": shape_report,
        "dataset_schema": dataset_schema,
        "num_samples": num_samples,
        "hardware": _hardware_line(hardware),
        "user_instruction": instruction,
    }
    user_content = (
        "Generate the project for this state.\n\n<project_state>\n"
        + json.dumps(context, indent=1, default=str)
        + "\n</project_state>"
    )
    return await llm_client.generate_structured(
        GeneratedProject,
        system=SYSTEM_PROMPT,
        user_content=user_content,
        max_tokens=8000,
    )


def _write_workspace(workspace: Path, files: dict[str, str]) -> None:
    for path, content in files.items():
        clean = path.replace("\\", "/")
        if clean.startswith("/") or ".." in clean.split("/"):
            continue  # unsafe path — dropped rather than trusted (defense in depth)
        target = workspace / clean
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content[:MAX_FILE_BYTES], encoding="utf-8")


def _run_sandboxed(workspace: Path) -> SandboxGateResult:
    """Synchronous: ruff lint, then pytest, both sandboxed on a scratch
    workspace with no injected credentials."""

    def _tool(*args: str) -> CompletedProcess[str]:
        launch = sandbox_runner.resolve_launch(workspace, [sys.executable, "-m", *args])
        return sandbox_runner.run(launch, timeout=LINT_TEST_TIMEOUT_SECONDS)

    lint = _tool("ruff", "check", ".")
    if lint.returncode != 0:
        return SandboxGateResult(
            passed=False, lint_output=(lint.stdout + lint.stderr)[-4000:], test_output=""
        )

    test = _tool("pytest", "-q", "tests")
    return SandboxGateResult(
        passed=test.returncode == 0,
        lint_output=(lint.stdout + lint.stderr)[-4000:],
        test_output=(test.stdout + test.stderr)[-4000:],
    )


async def lint_and_test(model_code: str, generated_files: dict[str, str]) -> SandboxGateResult:
    """Materialize model.py + the generated files in a scratch workspace and
    run the FR-6.4 gate. Runs the blocking subprocess work off the event loop."""

    def _run() -> SandboxGateResult:
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            _write_workspace(workspace, {"model.py": model_code, **generated_files})
            return _run_sandboxed(workspace)

    try:
        return await asyncio.to_thread(_run)
    except sandbox_runner.SandboxUnavailable as exc:
        # Callers are API requests: say what is wrong instead of a bare 500.
        raise ApiError("sandbox.unavailable", str(exc), 503) from exc
