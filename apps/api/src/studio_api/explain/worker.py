"""Explainability worker (FR-11). v1: permutation feature importance for
tabular models — shuffle each feature and measure the drop in validation
accuracy. Higher drop ⇒ the model relies on that feature more."""

import uuid
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from studio_api.jobs.runtime import JobContext, job_handler
from studio_api.mlmodels.service import load_snapshot
from studio_api.models import (
    DatasetVersion,
    Explanation,
    ExplanationStatus,
    ModelVersion,
    RegistryVersion,
)
from studio_api.storage import service as storage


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
        assert model_version is not None
        if dataset_version is None or not registry_version.checkpoint_key:
            explanation.status = ExplanationStatus.failed
            explanation.error = "registered version lacks a checkpoint or dataset"
            session.add(explanation)
            await session.commit()
            return
        files = await load_snapshot(model_version.code_snapshot_key)
        entrypoint = model_version.entrypoint
        checkpoint_key = registry_version.checkpoint_key
        label_column = (
            (dataset_version.schema_info or {}).get("label_column") or "label"
        )

    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        for path, content in files.items():
            target = workspace / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        await storage.download_to("runs", checkpoint_key, str(workspace / "checkpoint.pt"))
        keys = await storage.list_keys("datasets", dataset_version.storage_prefix)
        csv_keys = [k for k in keys if k.endswith(".csv")]
        if not csv_keys:
            raise ValueError("explanation requires a tabular dataset version")
        await storage.download_to("datasets", csv_keys[0], str(workspace / "data.csv"))

        import asyncio

        result = await asyncio.to_thread(
            _permutation_importance, workspace, entrypoint, label_column
        )

    async with sessions() as session:
        explanation = await session.get(Explanation, explanation_id)
        assert explanation is not None
        explanation.status = ExplanationStatus.ready
        explanation.result = result
        session.add(explanation)
        await session.commit()


def _permutation_importance(
    workspace: Any, entrypoint: str, label_column: str
) -> dict[str, Any]:
    import importlib.util

    import numpy as np
    import pandas as pd
    import torch

    frame = pd.read_csv(workspace / "data.csv")
    features = frame.select_dtypes(include="number").drop(
        columns=[label_column], errors="ignore"
    )
    feature_names = [str(c) for c in features.columns]
    x = features.to_numpy(dtype="float32")
    classes = sorted(frame[label_column].unique())
    class_index = {c: i for i, c in enumerate(classes)}
    y = np.array([class_index[v] for v in frame[label_column]], dtype="int64")

    entry_file, entry_attr = entrypoint.split(":")
    spec = importlib.util.spec_from_file_location("usermodel", workspace / entry_file)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = getattr(module, entry_attr)()
    state = torch.load(workspace / "checkpoint.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    def accuracy(features_matrix: np.ndarray) -> float:
        with torch.no_grad():
            preds = torch.argmax(model(torch.tensor(features_matrix)), dim=-1).numpy()
        return float((preds == y).mean())

    baseline = accuracy(x)
    rng = np.random.default_rng(42)
    importances: list[dict[str, Any]] = []
    for i, name in enumerate(feature_names):
        permuted = x.copy()
        rng.shuffle(permuted[:, i])
        drop = baseline - accuracy(permuted)
        importances.append({"feature": name, "importance": round(drop, 4)})

    importances.sort(key=lambda d: d["importance"], reverse=True)
    return {
        "method": "permutation_importance",
        "baseline_accuracy": round(baseline, 4),
        "features": importances,
    }
