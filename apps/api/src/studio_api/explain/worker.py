"""Explainability worker (FR-11). Methods:
- permutation_importance (tabular): shuffle each feature and measure the
  drop in validation accuracy. Higher drop => the model relies on that
  feature more.
- shap (tabular): global (mean |SHAP value| per feature) and local
  (per-row feature contributions) via a model-agnostic permutation
  explainer.
- grad_cam / grad_cam_pp / saliency (image): pixel-attribution heatmaps for a few sample
  images per class, via captum — works on any CNN the platform scaffolds,
  found generically (no template-specific layer names needed).
- activation_maps (image, FR-11.1): what each Conv2d layer's filters
  actually fire on for one sample per class — every Conv2d found
  generically via forward hooks, channel-averaged into a heatmap per layer.
- embedding_projection (tabular + image + text, FR-11.4): 2-D t-SNE
  projection of penultimate-layer embeddings, colored by true label. The
  "penultimate layer" is found generically too: whatever feeds the model's
  last Linear layer, captured via a forward hook — no architecture-specific
  wiring.
- attention (text, FR-11.3): per-token attention weights from the last
  TransformerEncoderLayer's self-attention, for a few sample texts —
  found generically (last TransformerEncoderLayer in the model), with
  need_weights forced on via a direct call rather than relying on whatever
  the encoder layer's own forward happened to request internally.

This module stages the job (DB reads, snapshot and dataset downloads,
writing the result back) but no longer *runs* any of it: the methods above
all live in `explain_script.py` and execute in a subprocess through
`sandbox_runner.resolve_launch`, the same isolation seam as training, agent
snippets and the prediction inspector (R1.1). Before that, every method
`exec_module`-ed the registered `model.py` straight into this worker
process — the second half of docs/11-remaining-roadmap.md finding #1.
"""

import asyncio
import json
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from studio_api.explain.explain_script import EXPLAIN_SCRIPT
from studio_api.jobs.runtime import JobContext, job_handler
from studio_api.mlmodels.service import load_snapshot
from studio_api.models import (
    Dataset,
    DatasetVersion,
    Explanation,
    ExplanationStatus,
    Modality,
    ModelVersion,
    RegistryVersion,
)
from studio_api.sandbox_env import child_env
from studio_api.sandbox_runner import resolve_launch
from studio_api.settings import get_settings
from studio_api.storage import service as storage

TABULAR_METHODS = {"permutation_importance", "shap", "embedding_projection"}
IMAGE_METHODS = {
    "grad_cam",
    "grad_cam_pp",
    "saliency",
    "activation_maps",
    "embedding_projection",
}
TEXT_METHODS = {"attention", "embedding_projection"}
METHODS_BY_MODALITY = {
    Modality.tabular: TABULAR_METHODS,
    Modality.image: IMAGE_METHODS,
    Modality.text: TEXT_METHODS,
}

MAX_STDERR_CHARS = 2000


def _run_explain_script(workspace: Path, inputs: dict[str, Any]) -> dict[str, Any]:
    """Run one explanation in a sandboxed subprocess and return its result.

    Blocking on purpose — the caller hands it to `asyncio.to_thread`, exactly
    as it did when this was in-process compute. Unlike the trainer there is
    no progress to stream, so a plain `subprocess.run` with a timeout is
    enough; the timeout is new (in-process compute could previously hang the
    worker indefinitely) and sits below the 30-minute staleness window
    `jobs/service.py::reap_stale_jobs` uses, so a hung explanation fails as
    itself rather than later, anonymously, as a reaped job."""
    (workspace / "inputs.json").write_text(json.dumps(inputs, default=str), encoding="utf-8")
    (workspace / "explain_runner.py").write_text(EXPLAIN_SCRIPT, encoding="utf-8")
    launch = resolve_launch(workspace, [sys.executable, "explain_runner.py"])
    timeout = get_settings().explain_timeout_seconds
    try:
        proc = subprocess.run(
            launch.argv, cwd=launch.cwd, capture_output=True, text=True,
            timeout=timeout, env=child_env(launch.extra_env),
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"explanation timed out after {timeout}s") from exc

    result_path = workspace / "result.json"
    if proc.returncode != 0 or not result_path.exists():
        detail = proc.stderr[-MAX_STDERR_CHARS:].strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"the model's own code failed during explanation: {detail}")

    result: dict[str, Any] = json.loads(result_path.read_text(encoding="utf-8"))
    if result.get("validation_error"):
        # Re-raised as the ValueError it was before the subprocess conversion,
        # so `compute_explanation` records the same "ValueError: ..." text.
        raise ValueError(str(result["error"]))
    return result


@job_handler("analysis.explain")
async def compute_explanation(ctx: JobContext) -> None:
    from studio_api.datasets.ingest import _sessions

    explanation_id = uuid.UUID(str(ctx.args["explanation_id"]))
    engine, sessions = _sessions()
    try:
        await _run(ctx, sessions, explanation_id)
    except Exception as exc:  # noqa: BLE001 — record failure on the explanation
        async with sessions() as session:
            explanation = await session.get(Explanation, explanation_id)
            if explanation is not None:
                explanation.status = ExplanationStatus.failed
                explanation.error = f"{type(exc).__name__}: {exc}"
                session.add(explanation)
                await session.commit()
    finally:
        await engine.dispose()


async def _run(
    ctx: JobContext,
    sessions: async_sessionmaker[AsyncSession],
    explanation_id: uuid.UUID,
) -> None:
    async with sessions() as session:
        explanation = await session.get(Explanation, explanation_id)
        if explanation is None:
            return
        registry_version = await session.get(
            RegistryVersion, explanation.registry_version_id
        )
        assert registry_version is not None
        model_version = await session.get(ModelVersion, registry_version.model_version_id)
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
        assert model_version is not None
        if dataset_version is None or dataset is None or not registry_version.checkpoint_key:
            explanation.status = ExplanationStatus.failed
            explanation.error = "registered version lacks a checkpoint or dataset"
            session.add(explanation)
            await session.commit()
            return

        method = explanation.method
        modality = dataset.modality or Modality.tabular
        valid_methods = METHODS_BY_MODALITY.get(modality, TABULAR_METHODS)
        if method not in valid_methods:
            explanation.status = ExplanationStatus.failed
            explanation.error = (
                f"{method!r} does not apply to a {modality.value} dataset "
                f"(valid here: {sorted(valid_methods)})"
            )
            session.add(explanation)
            await session.commit()
            return

        files = await load_snapshot(model_version.code_snapshot_key)
        entrypoint = model_version.entrypoint
        checkpoint_key = registry_version.checkpoint_key
        input_shape = (model_version.shape_report or {}).get("input_shape")
        classes = (dataset_version.schema_info or {}).get("classes") or []
        label_column = (
            (dataset_version.schema_info or {}).get("label_column") or "label"
        )

    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        for path, content in files.items():
            target = workspace / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        await storage.download_to("runs", checkpoint_key, str(workspace / "checkpoint.pt"))

        inputs: dict[str, Any] = {
            "modality": modality.value,
            "method": method,
            "entrypoint": entrypoint,
        }
        if modality == Modality.image:
            from studio_api.training.executor import _fetch_dataset_images

            await _fetch_dataset_images(dataset_version, workspace / "images")
            inputs |= {"input_shape": input_shape, "classes": classes}
        elif modality == Modality.text:
            from studio_api.training.executor import _fetch_dataset_text

            await _fetch_dataset_text(dataset_version, workspace / "data.jsonl")
            vocab_key = checkpoint_key.rsplit("/", 1)[0] + "/vocab.json"
            await storage.download_to("runs", vocab_key, str(workspace / "vocab.json"))
            inputs |= {"seq_len": int((input_shape or [32])[0])}
        else:
            keys = await storage.list_keys("datasets", dataset_version.storage_prefix)
            csv_keys = [k for k in keys if k.endswith(".csv")]
            if not csv_keys:
                raise ValueError("explanation requires a tabular dataset version")
            await storage.download_to("datasets", csv_keys[0], str(workspace / "data.csv"))
            inputs |= {"label_column": label_column}

        result = await asyncio.to_thread(_run_explain_script, workspace, inputs)

    async with sessions() as session:
        explanation = await session.get(Explanation, explanation_id)
        assert explanation is not None
        explanation.status = ExplanationStatus.ready
        explanation.result = result
        session.add(explanation)
        await session.commit()
