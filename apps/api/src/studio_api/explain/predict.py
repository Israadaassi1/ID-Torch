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
from pathlib import Path
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from studio_api import sandbox_runner
from studio_api.errors import ApiError
from studio_api.explain.predict_script import PREDICT_SCRIPT
from studio_api.mlmodels.service import load_snapshot
from studio_api.models import (
    Dataset,
    DatasetVersion,
    MlModel,
    Modality,
    ModelTask,
    ModelVersion,
    RegistryVersion,
)
from studio_api.storage import service as storage
from studio_api.training.trainers import layout_trainer

TIMEOUT_SECONDS = 30
MAX_STDERR_CHARS = 2000


def _run_predict_script(workspace: Path, inputs: dict[str, Any]) -> dict[str, Any]:
    (workspace / "inputs.json").write_text(json.dumps(inputs, default=str), encoding="utf-8")
    (workspace / "predict_runner.py").write_text(PREDICT_SCRIPT, encoding="utf-8")
    try:
        launch = sandbox_runner.resolve_launch(workspace, [sys.executable, "predict_runner.py"])
        proc = sandbox_runner.run(launch, timeout=TIMEOUT_SECONDS)
    except sandbox_runner.SandboxUnavailable as exc:
        raise ApiError("sandbox.unavailable", str(exc), 503) from exc
    except subprocess.TimeoutExpired as exc:
        raise ApiError(
            "sandbox.timeout", f"Prediction timed out after {TIMEOUT_SECONDS}s.", 504
        ) from exc
    try:
        raw = sandbox_runner.read_output(workspace, "result.json") if proc.returncode == 0 else None
    except sandbox_runner.UnsafeWorkspaceFile as exc:
        raise ApiError("sandbox.failed", str(exc), 409) from exc
    if raw is None:
        raise ApiError(
            "sandbox.failed",
            "The model's own code raised an error while predicting.",
            409,
            {"stderr": proc.stderr[-MAX_STDERR_CHARS:]},
        )
    result: dict[str, Any] = json.loads(raw.decode("utf-8"))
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
    trainer = layout_trainer(dataset_version.schema_info if dataset_version else None)
    if trainer is not None and payload.get("explain_method"):
        raise ApiError(
            "validation.failed",
            f"Explanation is not available for {trainer.task.value.replace('_', ' ')} models yet.",
            422,
        )
    model = await session.get(MlModel, model_version.ml_model_id)
    is_seq2seq = model is not None and model.task == ModelTask.seq2seq
    if is_seq2seq and payload.get("explain_method"):
        raise ApiError(
            "validation.failed", "Explanation is not available for seq2seq models yet.", 422
        )
    is_image = dataset is not None and dataset.modality == Modality.image
    is_text = dataset is not None and dataset.modality == Modality.text
    is_audio = dataset is not None and dataset.modality == Modality.audio

    files = await load_snapshot(model_version.code_snapshot_key)

    with sandbox_runner.workspace() as workspace:
        for path, content in files.items():
            target = workspace / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        await storage.download_to(
            "runs", registry_version.checkpoint_key, str(workspace / "checkpoint.pt")
        )

        if is_seq2seq:
            text = payload.get("text")
            if not text:
                raise ApiError("validation.failed", "text is required for seq2seq models.", 422)
            vocab_key = registry_version.checkpoint_key.rsplit("/", 1)[0] + "/vocab.json"
            await storage.download_to("runs", vocab_key, str(workspace / "vocab.json"))
            inputs: dict[str, Any] = {
                "mode": "seq2seq",
                "entrypoint": model_version.entrypoint,
                "text": str(text),
            }
            return await asyncio.to_thread(_run_predict_script, workspace, inputs)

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
            mode = "image"
            if trainer is not None:
                mode = "segmentation" if trainer.task == ModelTask.segmentation else "detection"
            inputs = {
                "mode": mode,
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

        if is_audio:
            audio_base64 = payload.get("audio_base64")
            if not audio_base64:
                raise ApiError(
                    "validation.failed", "audio_base64 is required for audio models.", 422
                )
            # The trainer's feature recipe sits beside the checkpoint, like a
            # text model's vocab: the model is meaningless without it.
            recipe_key = registry_version.checkpoint_key.rsplit("/", 1)[0] + "/audio_features.json"
            try:
                await storage.download_to("runs", recipe_key, str(workspace / "recipe.json"))
            except Exception as exc:  # noqa: BLE001 — a missing object, in any backend's words
                raise ApiError(
                    "resource.conflict",
                    "This version has no audio feature recipe to run it with; retrain it.",
                    409,
                ) from exc
            recipe = json.loads((workspace / "recipe.json").read_text(encoding="utf-8"))
            inputs = {
                "mode": "audio",
                "entrypoint": model_version.entrypoint,
                "audio_base64": audio_base64,
                "recipe": recipe,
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
