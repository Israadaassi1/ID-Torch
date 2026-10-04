"""Run provenance (FR-8.1, R2.4): what the trainer actually ran under.

The trainer is spawned with `sys.executable` (see `executor._run_and_stream`),
i.e. the same interpreter as the worker process, so collecting this here is
exactly what the subprocess sees — no extra round trip to ask it."""

import platform
from typing import Any


def collect_environment() -> dict[str, Any]:
    """Best-effort snapshot: python/platform are always present; the torch
    fields degrade gracefully (never raise) if torch isn't importable here,
    e.g. this module runs outside the project's venv."""
    info: dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": None,
        "cuda_available": False,
        "device": "cpu",
    }
    try:
        import torch
    except ImportError:
        return info
    info["torch_version"] = torch.__version__
    try:
        info["cuda_available"] = bool(torch.cuda.is_available())
    except Exception:  # pragma: no cover — defensive: a driver issue shouldn't fail the run
        info["cuda_available"] = False
    info["device"] = "cuda" if info["cuda_available"] else "cpu"
    return info
