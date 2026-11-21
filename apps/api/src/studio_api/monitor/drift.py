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

from studio_api.email import send_email
from studio_api.events.service import emit
from studio_api.jobs.runtime import JobContext, job_handler
from studio_api.models import (
    Alert,
    AlertSeverity,
    Deployment,
    DriftReport,
    DriftSeverity,
    PredictionLog,
    Project,
    RegistryVersion,
    User,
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


KS_SIGNIFICANCE = 0.05


def ks_statistic(baseline: list[float], recent: list[float]) -> float:
    """Two-sample Kolmogorov-Smirnov statistic: the largest vertical gap
    between the two samples' empirical CDFs. A second, independent test
    alongside PSI (R6.2) — PSI can be tuned by bin count and floors small
    bins, where KS makes no binning choice at all."""
    if not baseline or not recent:
        return 0.0
    a = sorted(baseline)
    b = sorted(recent)
    na, nb = len(a), len(b)
    ia = ib = 0
    max_gap = 0.0
    for v in sorted(set(a) | set(b)):
        while ia < na and a[ia] <= v:
            ia += 1
        while ib < nb and b[ib] <= v:
            ib += 1
        max_gap = max(max_gap, abs(ia / na - ib / nb))
    return max_gap


def ks_p_value(statistic: float, n1: int, n2: int) -> float:
    """Asymptotic two-sided p-value for a KS statistic, via the standard
    Kolmogorov distribution series (the same approximation scipy falls back
    to for large samples) — implemented directly so this module keeps no
    dependency beyond the stdlib for its statistics, matching psi()."""
    if n1 == 0 or n2 == 0:
        return 1.0
    n_eff = n1 * n2 / (n1 + n2)
    lam = (math.sqrt(n_eff) + 0.12 + 0.11 / math.sqrt(n_eff)) * statistic
    if lam < 0.2:
        return 1.0
    total = 0.0
    for k in range(1, 101):
        term = (-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam)
        total += term
        if abs(term) < 1e-10:
            break
    return max(0.0, min(1.0, 2 * total))


def categorical_psi(baseline: Sequence[Any], recent: Sequence[Any]) -> float:
    """PSI over categorical values (R6.2: prediction drift on the model's own
    `argmax` class distribution) — proportions per category directly, no
    continuous binning. A category present in only one side is floored the
    same way `psi()` floors an empty bin, not divided by zero."""
    if not baseline or not recent:
        return 0.0
    b_total = len(baseline)
    r_total = len(recent)
    score = 0.0
    for category in set(baseline) | set(recent):
        b = max(baseline.count(category) / b_total, 1e-4)
        r = max(recent.count(category) / r_total, 1e-4)
        score += (r - b) * math.log(r / b)
    return score


def out_of_range_rate(baseline_col: list[float], recent_col: list[float]) -> float:
    """R6.2 data quality: the fraction of recent values that fall outside the
    baseline's observed [min, max] — extrapolation beyond the training
    distribution, a simpler and different signal than PSI's shape shift."""
    if not baseline_col or not recent_col:
        return 0.0
    lo, hi = min(baseline_col), max(baseline_col)
    outside = sum(1 for v in recent_col if v < lo or v > hi)
    return outside / len(recent_col)


def data_quality_report(
    baseline: list[list[float]], recent: list[list[float]], error_rate: float
) -> dict[str, Any]:
    """R6.2: per-feature out-of-range rate plus the endpoint's own error rate
    over the same recent window — both were previously never written despite
    `DriftReport.data_quality` existing as a column since day one."""
    n_features = len(baseline[0]) if baseline else 0
    per_feature: dict[str, float] = {}
    for f in range(n_features):
        base_col = [row[f] for row in baseline if len(row) > f]
        recent_col = [row[f] for row in recent if len(row) > f]
        if base_col and recent_col:
            per_feature[f"feature_{f}"] = round(out_of_range_rate(base_col, recent_col), 4)
    return {"error_rate": round(error_rate, 4), "out_of_range_rate": per_feature}


def flatten_argmax(predictions: Sequence[Any]) -> list[int]:
    """Each `PredictionLog.prediction` dict's `argmax` is one int per sample
    in that call's batch (never a bare scalar — `inference.predict` always
    unsqueezes to a batch of at least 1). Flattens across rows and tolerates
    the field being absent (older logs, or a non-classification response)."""
    out: list[int] = []
    for prediction in predictions:
        if not isinstance(prediction, dict):
            continue
        argmax = prediction.get("argmax")
        if argmax is None:
            continue
        if isinstance(argmax, list):
            out.extend(int(x) for x in argmax)
        else:
            out.append(int(argmax))
    return out


def prediction_drift_report(prior: Sequence[Any], recent: Sequence[Any]) -> dict[str, Any] | None:
    """R6.2: has the model's own *output* distribution shifted since the
    endpoint's earliest logged predictions? Tracked via the predicted class
    (`argmax`), which is always well-defined for classification; for a
    regression head it is always 0 on both sides (see `flatten_argmax`), so
    this correctly reports no drift rather than a misleading number."""
    if not prior or not recent:
        return None
    score = categorical_psi(prior, recent)
    return {"psi": round(score, 4), "severity": severity_for(score).value}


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

    registry_version = await session.get(RegistryVersion, deployment.registry_version_id)
    if registry_version is None or registry_version.dataset_version_id is None:
        return None
    dataset_version = await session.get(DatasetVersion, registry_version.dataset_version_id)
    if dataset_version is None:
        return None

    schema = dataset_version.schema_info or {}
    label = schema.get("label_column") or "label"
    columns = [
        c["name"]
        for c in schema.get("columns", [])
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
        # R6.2: error rate and prediction drift, over independent queries so
        # the input-drift path above (already relied on for alerting) is
        # untouched either way.
        recent_calls = (
            await session.execute(
                select(PredictionLog.prediction, PredictionLog.is_error)
                .where(PredictionLog.deployment_id == deployment_id)
                .order_by(PredictionLog.created_at.desc())
                .limit(500)
            )
        ).all()
        prior_predictions = (
            await session.scalars(
                select(PredictionLog.prediction)
                .where(
                    PredictionLog.deployment_id == deployment_id,
                    PredictionLog.is_error.is_(False),
                )
                .order_by(PredictionLog.created_at.asc())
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
    per_feature_ks_p: dict[str, float] = {}
    for f in range(n_features):
        base_col = [row[f] for row in baseline if len(row) > f]
        recent_col = [row[f] for row in recent if len(row) > f]
        if base_col and recent_col:
            per_feature[f"feature_{f}"] = round(psi(base_col, recent_col), 4)
            statistic = ks_statistic(base_col, recent_col)
            per_feature_ks_p[f"feature_{f}"] = round(
                ks_p_value(statistic, len(base_col), len(recent_col)), 4
            )

    max_psi = max(per_feature.values(), default=0.0)
    severity = severity_for(max_psi)
    ks_significant_features = sorted(
        name for name, p in per_feature_ks_p.items() if p < KS_SIGNIFICANCE
    )

    error_rate = sum(1 for _, is_err in recent_calls if is_err) / len(recent_calls)
    quality = data_quality_report(baseline, recent, error_rate)
    pred_drift = prediction_drift_report(
        flatten_argmax(prior_predictions),
        flatten_argmax([p for p, is_err in recent_calls if not is_err]),
    )

    # Lazy (matches learning/explainers.py's _ai_explainer): keeps this
    # module's pure PSI/severity logic importable without the AI client's
    # dependencies pulled in for every caller, most of which never hit this.
    narrative: str | None = None
    if severity != DriftSeverity.ok:
        from studio_api import quotas
        from studio_api.agent import llm_client

        async with sessions() as quota_session:
            quota_ok = await quotas.ai_quota_ok(quota_session, project_id)
        # Quota-exhausted degrades the same as "not configured" — the
        # narrative is a nice-to-have on top of the PSI/KS numbers already
        # computed and stored above, never worth failing the drift job over.
        if llm_client.is_configured() and quota_ok:
            # Alert copy — cheap tier (docs/06-ai-agent-spec.md §2): a short
            # summary + action, not an analytical task worth opus pricing.
            rec, usage = await llm_client.generate_structured(
                DriftRecommendation,
                system=SYSTEM_PROMPT,
                user_content=(
                    "Per-feature input drift (PSI):\n"
                    + "\n".join(f"{k}: {v}" for k, v in per_feature.items())
                ),
                model=llm_client.CHEAP_MODEL,
                max_tokens=512,
                thinking=False,
            )
            narrative = f"**{rec.summary}**\n\n{rec.recommended_action}"

    async with sessions() as session:
        report = DriftReport(
            deployment_id=deployment_id,
            job_id=ctx.job_id,
            window={"n_recent": len(recent), "n_baseline": len(baseline)},
            input_drift={
                "per_feature_psi": per_feature,
                "max_psi": max_psi,
                "ks_p_values": per_feature_ks_p,
                "ks_significant_features": ks_significant_features,
            },
            prediction_drift=pred_drift,
            data_quality=quality,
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

        if severity != DriftSeverity.ok:
            project = await session.get(Project, project_id)
            owner = await session.get(User, project.owner_id) if project is not None else None
            if project is not None and owner is not None:
                await send_email(
                    owner.email,
                    f"[{severity.value.title()}] Input drift detected in {project.name}",
                    "Feature distributions for a deployed model have shifted from the "
                    f"training baseline (max PSI {max_psi:.3f}). Review the alert in "
                    "Studio for details and recommended actions.",
                )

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
