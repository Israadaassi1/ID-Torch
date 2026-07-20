"""Drift detection (FR-14.3/14.4).

Population Stability Index (PSI) per input feature: recent prediction
inputs vs the training-distribution baseline (the dataset the deployed
version was trained on). Severity thresholds follow the common PSI bands
(<0.1 stable, 0.1-0.25 moderate, >0.25 significant). A warning+ report
raises an alert with a key-gated AI recommendation."""

import math
import uuid
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from studio_api.agent import llm_client
from studio_api.events.service import emit
from studio_api.jobs.runtime import JobContext, job_handler
from studio_api.models import (
    Alert,
    AlertSeverity,
    Deployment,
    DriftReport,
    DriftSeverity,
    PredictionLog,
    RegistryVersion,
)

PSI_WARNING = 0.1
PSI_CRITICAL = 0.25
N_BINS = 10
MIN_RECENT = 20  # need enough recent samples to be meaningful


def _bins(values: list[float], n: int = N_BINS) -> list[float]:
    lo, hi = min(values), max(values)
    if lo == hi:
        hi = lo + 1.0
    step = (hi - lo) / n
    return [lo + i * step for i in range(n + 1)]


def _histogram(values: list[float], edges: list[float]) -> list[float]:
    counts = [0] * (len(edges) - 1)
    for v in values:
        for i in range(len(edges) - 1):
            if v <= edges[i + 1] or i == len(edges) - 2:
                counts[i] += 1
                break
    total = sum(counts) or 1
    return [c / total for c in counts]


def psi(baseline: list[float], recent: list[float]) -> float:
    """Population Stability Index between two 1-D samples."""
    edges = _bins(baseline)
    base_dist = _histogram(baseline, edges)
    recent_dist = _histogram(recent, edges)
    score = 0.0
    for b, r in zip(base_dist, recent_dist, strict=True):
        b_adj = max(b, 1e-4)
        r_adj = max(r, 1e-4)
        score += (r_adj - b_adj) * math.log(r_adj / b_adj)
    return score


def severity_for(max_psi: float) -> DriftSeverity:
    if max_psi >= PSI_CRITICAL:
        return DriftSeverity.critical
    if max_psi >= PSI_WARNING:
        return DriftSeverity.warning
    return DriftSeverity.ok


class DriftRecommendation(BaseModel):
    summary: str = Field(description="One or two sentences: what drifted and the risk")
    recommended_action: str = Field(
        description="Concrete next step (retrain, investigate feature X, etc.)"
    )


SYSTEM_PROMPT = """You are the monitoring analyst inside PyTorch Studio AI. Input drift was \
detected on a deployed model. Explain it and recommend an action, grounded strictly in \
the per-feature PSI values provided. Do not invent feature names. Be concise."""


async def _baseline_inputs(
    session: AsyncSession, deployment: Deployment
) -> list[list[float]] | None:
    """Reconstruct the training feature distribution from the dataset the
    deployed version trained on. v1 tabular: read the dataset CSV columns."""
    from studio_api.models import DatasetVersion
    from studio_api.storage import service as storage

    registry_version = await session.get(
        RegistryVersion, deployment.registry_version_id
    )
    if registry_version is None or registry_version.dataset_version_id is None:
        return None
    dataset_version = await session.get(
        DatasetVersion, registry_version.dataset_version_id
    )
    if dataset_version is None:
        return None

    schema = dataset_version.schema_info or {}
    label = schema.get("label_column") or "label"
    columns = [
        c["name"] for c in schema.get("columns", [])
        if c.get("dtype", "").startswith(("int", "float")) and c["name"] != label
    ]
    if not columns:
        return None

    import csv
    import io
    import tempfile
    from pathlib import Path

    keys = await storage.list_keys("datasets", dataset_version.storage_prefix)
    csv_keys = [k for k in keys if k.endswith(".csv")]
    if not csv_keys:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / "data.csv"
        await storage.download_to("datasets", csv_keys[0], str(local))
        text = local.read_text(encoding="utf-8")
    reader = csv.DictReader(io.StringIO(text))
    rows: list[list[float]] = []
    for row in reader:
        try:
            rows.append([float(row[c]) for c in columns])
        except (ValueError, KeyError):
            continue
    return rows or None


@job_handler("analysis.drift_check")
async def drift_check(ctx: JobContext) -> None:
    from studio_api.datasets.ingest import _sessions

    deployment_id = uuid.UUID(str(ctx.args["deployment_id"]))
    engine, sessions = _sessions()
    try:
        await _run_drift(sessions, ctx, deployment_id)
    finally:
        await engine.dispose()


async def _run_drift(
    sessions: async_sessionmaker[AsyncSession],
    ctx: JobContext,
    deployment_id: uuid.UUID,
) -> None:
    async with sessions() as session:
        deployment = await session.get(Deployment, deployment_id)
        if deployment is None:
            return
        recent_rows = (
            await session.scalars(
                select(PredictionLog.inputs)
                .where(
                    PredictionLog.deployment_id == deployment_id,
                    PredictionLog.is_error.is_(False),
                )
                .order_by(PredictionLog.created_at.desc())
                .limit(500)
            )
        ).all()
        baseline = await _baseline_inputs(session, deployment)
        project_id = deployment.project_id

    recent = _flatten_samples(recent_rows)
    if baseline is None or len(recent) < MIN_RECENT:
        return  # not enough signal to assess

    n_features = len(baseline[0])
    per_feature: dict[str, float] = {}
    for f in range(n_features):
        base_col = [row[f] for row in baseline if len(row) > f]
        recent_col = [row[f] for row in recent if len(row) > f]
        if base_col and recent_col:
            per_feature[f"feature_{f}"] = round(psi(base_col, recent_col), 4)

    max_psi = max(per_feature.values(), default=0.0)
    severity = severity_for(max_psi)

    narrative: str | None = None
    if severity != DriftSeverity.ok and llm_client.is_configured():
        rec, usage = await llm_client.generate_structured(
            DriftRecommendation,
            system=SYSTEM_PROMPT,
            user_content=(
                "Per-feature input drift (PSI):\n"
                + "\n".join(f"{k}: {v}" for k, v in per_feature.items())
            ),
        )
        narrative = f"**{rec.summary}**\n\n{rec.recommended_action}"

    async with sessions() as session:
        report = DriftReport(
            deployment_id=deployment_id,
            job_id=ctx.job_id,
            window={"n_recent": len(recent), "n_baseline": len(baseline)},
            input_drift={"per_feature_psi": per_feature, "max_psi": max_psi},
            severity=severity,
            narrative_md=narrative,
        )
        session.add(report)
        if severity != DriftSeverity.ok:
            session.add(
                Alert(
                    project_id=project_id,
                    deployment_id=deployment_id,
                    severity=(
                        AlertSeverity.critical
                        if severity == DriftSeverity.critical
                        else AlertSeverity.warning
                    ),
                    title=f"Input drift detected (max PSI {max_psi:.2f})",
                    body_md=(
                        "Feature distributions have shifted from the training "
                        f"baseline. Max PSI is {max_psi:.3f}."
                    ),
                    ai_recommendation_md=narrative,
                )
            )
        await session.commit()

    await emit(
        None,
        event="deployment.drift",
        project_id=project_id,
        payload={"deployment_id": str(deployment_id), "severity": severity.value},
        record_activity=False,
    )


def _flatten_samples(rows: Sequence[Any]) -> list[list[float]]:
    """PredictionLog.inputs may be a single vector or a batch; normalize to
    a list of feature vectors."""
    out: list[list[float]] = []
    for inputs in rows:
        if not isinstance(inputs, list) or not inputs:
            continue
        if isinstance(inputs[0], list):
            out.extend([[float(x) for x in sample] for sample in inputs])
        else:
            out.append([float(x) for x in inputs])
    return out
