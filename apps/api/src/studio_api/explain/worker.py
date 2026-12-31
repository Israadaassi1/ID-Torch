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

import json
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from studio_api import sandbox_runner
from studio_api.errors import ApiError
from studio_api.explain.explain_script import EXPLAIN_SCRIPT
from studio_api.jobs.runtime import JobCancelled, JobContext, job_handler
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
from studio_api.settings import get_settings
from studio_api.storage import service as storage
from studio_api.training.trainers import refuse_per_region, refuse_seq2seq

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


def _run_explain_script(
    workspace: Path, inputs: dict[str, Any], cancel: threading.Event | None = None
) -> dict[str, Any]:
    """Run one explanation in a sandboxed subprocess and return its result.

    Blocking on purpose — the caller hands it to `JobContext.run_in_thread`,
    which sets `cancel` if the job is cancelled. Unlike the trainer there is
    no progress to stream, so `sandbox_runner.run` with a timeout is
    enough; the timeout is new (in-process compute could previously hang the
    worker indefinitely) and sits below the 30-minute staleness window
    `jobs/service.py::reap_stale_jobs` uses, so a hung explanation fails as
    itself rather than later, anonymously, as a reaped job."""
    (workspace / "inputs.json").write_text(json.dumps(inputs, default=str), encoding="utf-8")
    (workspace / "explain_runner.py").write_text(EXPLAIN_SCRIPT, encoding="utf-8")
    launch = sandbox_runner.resolve_launch(workspace, [sys.executable, "explain_runner.py"])
    timeout = get_settings().explain_timeout_seconds
    try:
        proc = sandbox_runner.run(launch, timeout=timeout, cancel=cancel)
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"explanation timed out after {timeout}s") from exc

    raw = sandbox_runner.read_output(workspace, "result.json") if proc.returncode == 0 else None
    if raw is None:
        detail = proc.stderr[-MAX_STDERR_CHARS:].strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"the model's own code failed during explanation: {detail}")

    result: dict[str, Any] = json.loads(raw.decode("utf-8"))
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
    except JobCancelled:
        raise  # jobs/abandoned.py closes out the explanation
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

        try:  # queued before the router refused these
            refuse_per_region(dataset_version.schema_info, "Explanation")
            await refuse_seq2seq(session, registry_version.model_version_id, "Explanation")
        except ApiError as exc:
            explanation.status = ExplanationStatus.failed
            explanation.error = exc.message
            session.add(explanation)
            await session.commit()
            return

        method = explanation.method
        modality = dataset.modality or Modality.tabular
        valid_methods = METHODS_BY_MODALITY.get(modality)
        if valid_methods is None or method not in valid_methods:
            explanation.status = ExplanationStatus.failed
            # An audio/video model used to fall through to the tabular
            # methods and then fail on "requires a tabular dataset", which
            # blamed the wrong thing (R4.8).
            explanation.error = (
                f"Explanations aren't available for {modality.value} datasets yet."
                if valid_methods is None
                else f"{method!r} does not apply to a {modality.value} dataset "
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

    from studio_api.datasets.ingest import download_file

    with sandbox_runner.workspace() as workspace:
        for path, content in files.items():
            target = workspace / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        await download_file(ctx, "runs", checkpoint_key, workspace / "checkpoint.pt")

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
            await download_file(ctx, "runs", vocab_key, workspace / "vocab.json")
            inputs |= {"seq_len": int((input_shape or [32])[0])}
        else:
            keys = await storage.list_keys("datasets", dataset_version.storage_prefix)
            csv_keys = [k for k in keys if k.endswith(".csv")]
            if not csv_keys:
                raise ValueError("explanation requires a tabular dataset version")
            await download_file(ctx, "datasets", csv_keys[0], workspace / "data.csv")
            inputs |= {"label_column": label_column}

        result = await ctx.run_in_thread(
            lambda cancel: _run_explain_script(workspace, inputs, cancel)
        )

    async with sessions() as session:
        await ctx.check_cancelled_in(session)
        explanation = await session.get(Explanation, explanation_id)
        assert explanation is not None
        explanation.status = ExplanationStatus.ready
        explanation.result = result
        session.add(explanation)
        await session.commit()
