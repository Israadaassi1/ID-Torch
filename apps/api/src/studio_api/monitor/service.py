"""Prediction logging + endpoint metric rollups (FR-14.1/14.2)."""

import statistics
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.models import EndpointMetricRollup, PredictionLog

# Sample every prediction at v1 scale; a sampling_rate config slots in here.
SAMPLE_RATE = 1.0


async def log_prediction(
    session: AsyncSession,
    deployment_id: uuid.UUID,
    inputs: list[Any],
    prediction: dict[str, Any],
    latency_ms: float,
    is_error: bool,
) -> None:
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


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(q * len(ordered)))
    return ordered[idx]


async def rollup_metrics(
    session: AsyncSession, deployment_id: uuid.UUID, window_minutes: int = 60
) -> EndpointMetricRollup:
    """Aggregate recent prediction logs into a serving-metrics rollup."""
    window_start = datetime.now(UTC) - timedelta(minutes=window_minutes)
    rows = (
        await session.execute(
            select(PredictionLog.latency_ms, PredictionLog.is_error).where(
                PredictionLog.deployment_id == deployment_id,
                PredictionLog.created_at >= window_start,
            )
        )
    ).all()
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
        "errors_window": rollup.errors,
        "p50_ms": round(rollup.p50_ms, 2),
        "p95_ms": round(rollup.p95_ms, 2),
        "p99_ms": round(rollup.p99_ms, 2),
        "mean_ms_all_time": round(mean_latency, 2),
        "total_predictions": int(total or 0),
    }
