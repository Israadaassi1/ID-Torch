"""Prediction inspector (FR-11.5): run any registered model on a single
sample and return its confidence distribution. Deliberately lighter than
the explain worker — no background job, no full dataset re-download, just
the checkpoint + model.py + (for images) the class list already sitting on
the dataset version row.

Runs the user's `model.py` in a subprocess (R1.1), not `exec_module`-ed into
this process — see `predict_script.py` for why that script has no
`studio_api` import of its own. This was the more exposed of the two
in-process model executions the roadmap flagged (docs/11-remaining-roadmap.md
finding #1): a prediction inspector call is user-initiated and synchronous,
not a background job — nothing about this environment's trust boundary
protected the API process from it before this.
"""

import asyncio
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.errors import ApiError
from studio_api.explain.predict_script import PREDICT_SCRIPT
from studio_api.mlmodels.service import load_snapshot
from studio_api.models import Dataset, DatasetVersion, Modality, ModelVersion, RegistryVersion
from studio_api.sandbox_env import child_env
from studio_api.sandbox_runner import resolve_launch
from studio_api.storage import service as storage

TIMEOUT_SECONDS = 30
MAX_STDERR_CHARS = 2000


def _run_predict_script(workspace: Path, inputs: dict[str, Any]) -> dict[str, Any]:
    (workspace / "inputs.json").write_text(json.dumps(inputs, default=str), encoding="utf-8")
    (workspace / "predict_runner.py").write_text(PREDICT_SCRIPT, encoding="utf-8")
    launch = resolve_launch(workspace, [sys.executable, "predict_runner.py"])
    try:
        proc = subprocess.run(
            launch.argv, cwd=launch.cwd, capture_output=True, text=True,
            timeout=TIMEOUT_SECONDS, env=child_env(launch.extra_env),
        )
    except subprocess.TimeoutExpired as exc:
        raise ApiError(
            "sandbox.timeout", f"Prediction timed out after {TIMEOUT_SECONDS}s.", 504
        ) from exc
    result_path = workspace / "result.json"
    if proc.returncode != 0 or not result_path.exists():
        raise ApiError(
            "sandbox.failed",
            "The model's own code raised an error while predicting.",
            409,
            {"stderr": proc.stderr[-MAX_STDERR_CHARS:]},
        )
    result: dict[str, Any] = json.loads(result_path.read_text(encoding="utf-8"))
    if result.get("validation_error"):
        raise ApiError("validation.failed", str(result["error"]), 422)
    return result


async def predict_sample(
    session: AsyncSession, registry_version: RegistryVersion, payload: dict[str, Any]
) -> dict[str, Any]:
    model_version = await session.get(ModelVersion, registry_version.model_version_id)
    if model_version is None or not registry_version.checkpoint_key:
        raise ApiError("resource.conflict", "This version has no checkpoint to run.", 409)
    dataset_version = (
        await session.get(DatasetVersion, registry_version.dataset_version_id)
        if registry_version.dataset_version_id
        else None
    )
    dataset = (
        await session.get(Dataset, dataset_version.dataset_id)
        if dataset_version is not None
        else None
    )
    is_image = dataset is not None and dataset.modality == Modality.image
    is_text = dataset is not None and dataset.modality == Modality.text

    files = await load_snapshot(model_version.code_snapshot_key)

    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        for path, content in files.items():
            target = workspace / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        await storage.download_to(
            "runs", registry_version.checkpoint_key, str(workspace / "checkpoint.pt")
        )

        if is_image:
            image_base64 = payload.get("image_base64")
            if not image_base64:
                raise ApiError(
                    "validation.failed", "image_base64 is required for image models.", 422
                )
            input_shape = (model_version.shape_report or {}).get("input_shape") or [3, 32, 32]
            classes = (
                (dataset_version.schema_info or {}).get("classes")
                if dataset_version is not None
                else None
            ) or []
            inputs = {
                "mode": "image",
                "entrypoint": model_version.entrypoint,
                "image_base64": image_base64,
                "input_shape": input_shape,
                "classes": classes,
                "explain_method": payload.get("explain_method"),
            }
            return await asyncio.to_thread(_run_predict_script, workspace, inputs)

        if is_text:
            text = payload.get("text")
            if not text:
                raise ApiError("validation.failed", "text is required for text models.", 422)
            vocab_key = registry_version.checkpoint_key.rsplit("/", 1)[0] + "/vocab.json"
            await storage.download_to("runs", vocab_key, str(workspace / "vocab.json"))
            inputs = {
                "mode": "text",
                "entrypoint": model_version.entrypoint,
                "text": str(text),
                "explain_method": payload.get("explain_method"),
            }
            return await asyncio.to_thread(_run_predict_script, workspace, inputs)

        raw_inputs = payload.get("inputs")
        if not raw_inputs:
            raise ApiError("validation.failed", "inputs is required for tabular models.", 422)
        inputs = {
            "mode": "tabular",
            "entrypoint": model_version.entrypoint,
            "inputs": [float(v) for v in raw_inputs],
        }
        return await asyncio.to_thread(_run_predict_script, workspace, inputs)
