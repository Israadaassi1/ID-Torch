"""In-process inference runtime (FR-13.3).

Serves predictions from a build's exported TorchScript artifact, cached
by build id. This is the managed-endpoint serving seam; per-endpoint
containers (ADR-7) replace this module without touching the API surface."""

import asyncio
import tempfile
import uuid
from pathlib import Path
from typing import Any

from studio_api.errors import ApiError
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


def _check_token_ids(module: Any, tensor: Any) -> None:
    """422 if the ids can't index the model's embedding. The vocabulary size is
    read off the loaded TorchScript module, so builds that predate this need no
    signature field. With several embeddings the largest bounds the check: an
    id beyond it is certainly wrong, and a valid id is never rejected."""
    sizes = [
        m.weight.shape[0]
        for m in module.modules()
        if getattr(m, "original_name", None) == "Embedding"
    ]
    vocab_size = max(sizes, default=None)
    low, high = (int(tensor.min()), int(tensor.max())) if tensor.numel() else (0, 0)
    if low >= 0 and (vocab_size is None or high < vocab_size):
        return
    allowed = "not be negative" if vocab_size is None else f"be between 0 and {vocab_size - 1}"
    raise ApiError(
        "validation.failed", f"Token ids must {allowed}.", 422, {"vocab_size": vocab_size}
    )


async def predict(
    build_id: uuid.UUID,
    torchscript_key: str,
    inputs: list[list[float]] | list[float],
    dtype: str = "float32",
    input_shape: list[int] | None = None,
) -> dict[str, Any]:
    """Run a forward pass. `inputs` is a single sample or a batch. `dtype`
    must match what the build was traced with — "long" for token-input
    (text) models, since the traced graph's first op (nn.Embedding) rejects
    anything else; "float32" for everything else.

    `input_shape` (one sample, no batch dimension) is only consulted once the
    inputs have failed, to tell a bad request (422) from a broken model: a
    model that accepts sizes other than the traced one keeps working."""
    module = await _load_module(build_id, torchscript_key)

    def _run() -> dict[str, Any]:
        import torch

        torch_dtype = torch.long if dtype == "long" else torch.float32
        expected = f"Expected one sample of shape {input_shape}, or a batch of them."
        details = {"expected_shape": input_shape, "dtype": dtype}
        try:
            # Ids are read as floats first: casting NaN to long gives garbage.
            values = torch.tensor(
                inputs, dtype=torch.float64 if torch_dtype == torch.long else torch_dtype
            )
        except (ValueError, TypeError, RuntimeError, OverflowError) as exc:
            raise ApiError(
                "validation.failed",
                f"Inputs are not a rectangular array of numbers. {expected}",
                422,
                details,
            ) from exc
        if not torch.isfinite(values).all():
            raise ApiError(
                "validation.failed", f"Inputs must be finite numbers. {expected}", 422, details
            )
        tensor = values.to(torch_dtype)
        if tensor.dim() == 1:
            tensor = tensor.unsqueeze(0)  # single sample → batch of 1
        try:
            with torch.no_grad():
                output = module(tensor)
        except Exception as exc:
            if input_shape is None or list(tensor.shape[1:]) == input_shape:
                if dtype == "long":
                    _check_token_ids(module, tensor)
                raise  # good input: the failure is the model's, not the caller's
            raise ApiError(
                "validation.failed",
                f"Inputs of shape {list(tensor.shape)} do not fit this model. {expected}",
                422,
                details,
            ) from exc
        if not torch.isfinite(output).all():
            # The model's fault, not the caller's, and unstorable as JSON.
            raise ApiError(
                "model.non_finite_output",
                "The model produced NaN or infinity for this input.",
                500,
            )
        probs = torch.softmax(output, dim=-1) if output.dim() >= 2 else output
        return {
            "output": output.tolist(),
            "argmax": torch.argmax(output, dim=-1).tolist() if output.dim() >= 2 else None,
            "probabilities": probs.tolist(),
        }

    return await asyncio.to_thread(_run)
