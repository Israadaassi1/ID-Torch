"""In-process inference runtime (FR-13.3).

Serves predictions from a build's exported TorchScript artifact, cached
by build id. This is the managed-endpoint serving seam; per-endpoint
containers (ADR-7) replace this module without touching the API surface."""

import asyncio
import tempfile
import uuid
from pathlib import Path
from typing import Any

from studio_api.storage import service as storage

_cache: dict[uuid.UUID, Any] = {}  # build_id -> torch.jit module
_lock = asyncio.Lock()


async def _load_module(build_id: uuid.UUID, torchscript_key: str) -> Any:
    async with _lock:
        cached = _cache.get(build_id)
        if cached is not None:
            return cached

    def _download_and_load() -> Any:
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "model.ts"
            # storage.download_to is async; do a sync boto call here instead.
            storage.s3().download_file("exports", torchscript_key, str(local))
            module = torch.jit.load(str(local), map_location="cpu")  # type: ignore[no-untyped-call]
            module.eval()
            return module

    module = await asyncio.to_thread(_download_and_load)
    async with _lock:
        _cache[build_id] = module
    return module


def evict(build_id: uuid.UUID) -> None:
    _cache.pop(build_id, None)


async def predict(
    build_id: uuid.UUID,
    torchscript_key: str,
    inputs: list[list[float]] | list[float],
    dtype: str = "float32",
) -> dict[str, Any]:
    """Run a forward pass. `inputs` is a single sample or a batch. `dtype`
    must match what the build was traced with — "long" for token-input
    (text) models, since the traced graph's first op (nn.Embedding) rejects
    anything else; "float32" for everything else."""
    module = await _load_module(build_id, torchscript_key)

    def _run() -> dict[str, Any]:
        import torch

        torch_dtype = torch.long if dtype == "long" else torch.float32
        tensor = torch.tensor(inputs, dtype=torch_dtype)
        if tensor.dim() == 1:
            tensor = tensor.unsqueeze(0)  # single sample → batch of 1
        with torch.no_grad():
            output = module(tensor)
        probs = torch.softmax(output, dim=-1) if output.dim() >= 2 else output
        return {
            "output": output.tolist(),
            "argmax": torch.argmax(output, dim=-1).tolist() if output.dim() >= 2 else None,
            "probabilities": probs.tolist(),
        }

    return await asyncio.to_thread(_run)
