"""Prediction logging + endpoint metric rollups (FR-14.1/14.2)."""

import random
import statistics
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.models import EndpointMetricRollup, PredictionLog

# Feature statistics are injected on demand, not every turn, but a
# flattened-image input can still be thousands of "features" — cap so the
# response stays bounded and useful (this is really meant for the low-
# dimensional tabular case; a wide input just gets its first N truncated).
MAX_FEATURES = 50


async def log_prediction(
    session: AsyncSession,
    deployment_id: uuid.UUID,
    inputs: list[Any],
    prediction: dict[str, Any],
    latency_ms: float,
    is_error: bool,
    sampling_rate: float = 1.0,
) -> None:
    """R6.4, FR-14.2: `sampling_rate` trades monitoring precision for
    storage/query cost on a noisy endpoint. An error is always logged
    regardless of sampling — errors are rare and valuable, and a sampled-
    out error would silently hide a real problem; only routine successful
    traffic gets thinned."""
    if not is_error and sampling_rate < 1.0 and random.random() >= sampling_rate:
        return
    session.add(
        PredictionLog(
            deployment_id=deployment_id,
            inputs=inputs,
            prediction=prediction,
            latency_ms=latency_ms,
            is_error=is_error,
        )
    )
    await session.commit()


def _flatten_samples(inputs: Any) -> list[list[float]]:
    """A PredictionLog's `inputs` is either one flat feature vector or a
    batch of them (same shape endpoint_predict itself accepts) — normalize
    to a list of per-sample feature vectors either way."""
    if isinstance(inputs, list) and inputs and isinstance(inputs[0], list):
        if inputs[0] and isinstance(inputs[0][0], list):
            return []  # images and the like have no per-feature statistics
        return [[float(v) for v in row] for row in inputs]
    if isinstance(inputs, list):
        return [[float(v) for v in inputs]]
    return []


async def feature_statistics(
    session: AsyncSession, deployment_id: uuid.UUID, window_minutes: int = 60
) -> list[dict[str, Any]]:
    """Per-feature-index mean/min/max/std over real recent traffic (R6.4,
    FR-14.2) — what the endpoint is actually being asked to predict on
    right now, distinct from drift's "vs. the training baseline" question.
    Error requests are excluded (often malformed, not representative)."""
    window_start = datetime.now(UTC) - timedelta(minutes=window_minutes)
    rows = (
        await session.scalars(
            select(PredictionLog.inputs).where(
                PredictionLog.deployment_id == deployment_id,
                PredictionLog.created_at >= window_start,
                PredictionLog.is_error.is_(False),
            )
        )
    ).all()

    samples: list[list[float]] = []
    for inputs in rows:
        samples.extend(_flatten_samples(inputs))
    if not samples:
        return []

    num_features = min(min(len(s) for s in samples), MAX_FEATURES)
    stats: list[dict[str, Any]] = []
    for i in range(num_features):
        values = [s[i] for s in samples if len(s) > i]
        stats.append(
            {
                "feature_index": i,
                "count": len(values),
                "mean": round(statistics.fmean(values), 4),
                "min": round(min(values), 4),
                "max": round(max(values), 4),
                "std": round(statistics.pstdev(values), 4) if len(values) > 1 else 0.0,
            }
        )
    return stats


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(q * len(ordered)))
    return ordered[idx]


async def rollup_metrics(
    session: AsyncSession,
    deployment_id: uuid.UUID,
    window_minutes: int = 60,
    window_end: datetime | None = None,
) -> EndpointMetricRollup:
    """Aggregate prediction logs in [end - window_minutes, end) into a
    serving-metrics rollup. With no `window_end` the window starts
    window_minutes before now and has no upper bound: rows are stamped by the
    database's clock, so capping at this host's now() would drop the newest
    ones whenever that clock runs ahead. A caller passing a `window_end`
    gets a bounded historical window — e.g. R6.3's anomaly rule compares
    the current hour against a 24h baseline ending where the current hour
    begins, so the two windows never overlap."""
    end = window_end or datetime.now(UTC)
    window_start = end - timedelta(minutes=window_minutes)
    query = select(PredictionLog.latency_ms, PredictionLog.is_error).where(
        PredictionLog.deployment_id == deployment_id,
        PredictionLog.created_at >= window_start,
    )
    if window_end is not None:
        query = query.where(PredictionLog.created_at < window_end)
    rows = (await session.execute(query)).all()
    latencies = [r[0] for r in rows]
    errors = sum(1 for r in rows if r[1])
    rollup = EndpointMetricRollup(
        deployment_id=deployment_id,
        window_start=window_start,
        requests=len(rows),
        errors=errors,
        p50_ms=_percentile(latencies, 0.50),
        p95_ms=_percentile(latencies, 0.95),
        p99_ms=_percentile(latencies, 0.99),
    )
    return rollup


async def live_metrics(
    session: AsyncSession, deployment_id: uuid.UUID, window_minutes: int = 60
) -> dict[str, Any]:
    """Computed-on-read metrics for the console (no persistence needed)."""
    rollup = await rollup_metrics(session, deployment_id, window_minutes)
    mean_latency = 0.0
    latency_rows = (
        await session.scalars(
            select(PredictionLog.latency_ms).where(
                PredictionLog.deployment_id == deployment_id
            )
        )
    ).all()
    if latency_rows:
        mean_latency = statistics.fmean(latency_rows)
    total = await session.scalar(
        select(func.count())
        .select_from(PredictionLog)
        .where(PredictionLog.deployment_id == deployment_id)
    )
    return {
        "requests_window": rollup.requests,
        # R6.4: a rate, not just a raw count — comparable across windows of
        # different lengths, which the console's own live window may use.
        "requests_per_minute": round(rollup.requests / window_minutes, 2),
        "errors_window": rollup.errors,
        "p50_ms": round(rollup.p50_ms, 2),
        "p95_ms": round(rollup.p95_ms, 2),
        "p99_ms": round(rollup.p99_ms, 2),
        "mean_ms_all_time": round(mean_latency, 2),
        "total_predictions": int(total or 0),
    }
