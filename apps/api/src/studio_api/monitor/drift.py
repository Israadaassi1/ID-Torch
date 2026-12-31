"""Drift detection (FR-14.3/14.4).

Population Stability Index (PSI) per input feature: recent prediction
inputs vs the training-distribution baseline (the dataset the deployed
version was trained on). Severity thresholds follow the common PSI bands
(<0.1 stable, 0.1-0.25 moderate, >0.25 significant). A warning+ report
raises an alert, which gets an AI explanation after it is stored and sent."""

import csv
import io
import logging
import math
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from studio_api.events.service import emit
from studio_api.jobs.runtime import JobContext, job_handler
from studio_api.models import (
    AlertSeverity,
    Deployment,
    DriftReport,
    DriftSeverity,
    PredictionLog,
    RegistryVersion,
    Run,
)
from studio_api.monitor.serving_alerts import (
    SUPPRESS_REPEAT_WITHIN,
    AlertRule,
    explain_alert,
    raise_alert,
)

PSI_WARNING = 0.1
PSI_CRITICAL = 0.25
N_BINS = 10
MIN_RECENT = 20  # need enough recent samples to be meaningful
# Missing and out-of-range values: the rise of a feature's share over the
# training data, in absolute terms.
SHARE_RISE_WARNING = 0.05
SHARE_RISE_CRITICAL = 0.25
MIN_BAD_REQUESTS = 3  # one or two bad requests, however large, are not a trend

logger = logging.getLogger("studio.monitor")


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


def bad_value_shares(
    rows: Sequence[tuple[Any, bool]],
    width: int,
    sampling_rate: float,
    is_bad: Callable[[int, Any], bool],
) -> tuple[list[float], list[int], int] | None:
    """Per feature: the share of live samples whose value `is_bad(feature, value)`,
    how many separate requests had one, and the number of samples seen.
    `rows` is (inputs, is_error). Errors are always logged and successes only at
    `sampling_rate`, so each success stands for 1/rate requests. None when
    successes were not logged at all, or nothing has this model's width."""
    if sampling_rate <= 0:
        return None
    requests = [0] * width
    weights = [0.0] * width
    total = 0.0
    samples = 0
    for inputs, is_error in rows:
        if not isinstance(inputs, list) or not inputs:
            continue
        weight = 1.0 if is_error else 1.0 / min(sampling_rate, 1.0)
        bad_here: set[int] = set()
        for sample in inputs if isinstance(inputs[0], list) else [inputs]:
            if len(sample) != width:
                continue
            total += weight
            samples += 1
            for i, value in enumerate(sample):
                if is_bad(i, value):
                    bad_here.add(i)
                    weights[i] += weight
        for i in bad_here:
            requests[i] += 1
    if not samples:
        return None
    return [w / total for w in weights], requests, samples


def missing_shares(
    rows: Sequence[tuple[Any, bool]], width: int, sampling_rate: float
) -> tuple[list[float], list[int], int] | None:
    """Missing or non-finite values, which the log keeps as null."""
    return bad_value_shares(rows, width, sampling_rate, lambda _, value: value is None)


def _share_rule(
    kind: str,
    what: str,
    columns: list[str],
    baseline: list[float],
    live: list[float],
    requests: list[int],
    samples: int,
) -> AlertRule | None:
    if samples < MIN_RECENT:
        return None
    risen = [
        (after - before, name, before, after)
        for name, before, after, count in zip(columns, baseline, live, requests, strict=True)
        if after - before > SHARE_RISE_WARNING and count >= MIN_BAD_REQUESTS
    ]
    if not risen:
        return None
    risen.sort(reverse=True)
    details = "; ".join(
        f"{name}: {after:.0%} now against {before:.0%} in training"
        for _, name, before, after in risen[:10]
    )
    more = f" (and {len(risen) - 10} more features)" if len(risen) > 10 else ""
    return AlertRule(
        kind=kind,
        title=f"{kind}: {len(risen)} feature(s), up to {risen[0][0]:.0%} above training"[:200],
        body_md=f"{what} across {samples} logged samples. {details}{more}.",
        severity=(
            AlertSeverity.critical if risen[0][0] >= SHARE_RISE_CRITICAL else AlertSeverity.warning
        ),
    )


def missing_values_rule(
    columns: list[str],
    baseline: list[float],
    live: list[float],
    requests: list[int],
    samples: int,
) -> AlertRule | None:
    """FR-14.3: features missing clearly more often now than in training."""
    return _share_rule(
        "Missing input values",
        "Missing or non-finite values rose over the training data",
        columns, baseline, live, requests, samples,
    )


def out_of_range_rule(
    columns: list[str], live: list[float], requests: list[int], samples: int
) -> AlertRule | None:
    """FR-14.3: features often outside the training data's [min, max], where
    the training share is zero by definition."""
    return _share_rule(
        "Out-of-range input values",
        "Values outside the training minimum and maximum appeared",
        columns, [0.0] * len(columns), live, requests, samples,
    )


def read_table(text: str, columns: list[str]) -> tuple[list[list[float]], list[float]]:
    """The complete rows of the training CSV, and each column's missing share
    over all rows. In a numeric column whatever is not a finite number
    ("", "NA", "nan", ...) is missing."""
    rows: list[list[float]] = []
    missing = [0] * len(columns)
    total = 0
    for row in csv.DictReader(io.StringIO(text)):
        total += 1
        values: list[float] = []
        for i, column in enumerate(columns):
            try:
                value = float(row[column])
            except (TypeError, ValueError, KeyError):
                value = math.nan
            if math.isfinite(value):
                values.append(value)
            else:
                missing[i] += 1
        if len(values) == len(columns):
            rows.append(values)
    return rows, [m / total if total else 0.0 for m in missing]


def flatten_argmax(predictions: Sequence[Any]) -> list[int]:
    """Each `PredictionLog.prediction` dict's `argmax` is one int per sample
    in that call's batch (never a bare scalar — `inference.predict` always
    unsqueezes to a batch of at least 1). Flattens across rows and tolerates
    the field being absent (older logs, or a non-classification response), and
    nested argmaxes (a sequence per sample)."""
    out: list[int] = []
    for prediction in predictions:
        if not isinstance(prediction, dict):
            continue
        argmax = prediction.get("argmax")
        if argmax is None:
            continue
        stack = [argmax]
        while stack:
            value = stack.pop()
            if isinstance(value, list):
                stack.extend(reversed(value))
            elif value is not None:
                out.append(int(value))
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


async def _baseline(
    session: AsyncSession, deployment: Deployment
) -> tuple[list[str], list[list[float]], list[float]] | None:
    """Reconstruct the training feature distribution from the dataset the
    deployed version trained on. v1 tabular: read the dataset CSV columns.
    Returns (columns, complete rows, missing share per column)."""
    from studio_api.models import DatasetVersion
    from studio_api.storage import service as storage
    from studio_api.training.trainers import is_seq2seq

    registry_version = await session.get(RegistryVersion, deployment.registry_version_id)
    if registry_version is None or registry_version.dataset_version_id is None:
        return None
    dataset_version = await session.get(DatasetVersion, registry_version.dataset_version_id)
    if dataset_version is None:
        return None

    # A seq2seq endpoint is sent token ids, which no column of its table holds.
    if await is_seq2seq(session, registry_version.model_version_id):
        return None

    schema = dataset_version.schema_info or {}
    # The label is chosen per run, not by the dataset.
    run = (
        await session.get(Run, registry_version.run_id)
        if registry_version.run_id is not None
        else None
    )
    label = (
        (run.config or {}).get("label_column") if run is not None else None
    ) or schema.get("label_column") or "label"
    columns = [
        c["name"]
        for c in schema.get("columns", [])
        if c.get("dtype", "").startswith(("int", "float")) and c["name"] != label
    ]
    if not columns:
        return None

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
    rows, missing = read_table(text, columns)
    return columns, rows, missing


@job_handler("analysis.drift_check")
async def drift_check(ctx: JobContext) -> None:
    from studio_api.datasets.ingest import _sessions

    deployment_id = uuid.UUID(str(ctx.args["deployment_id"]))
    engine, sessions = _sessions()
    raised: list[tuple[uuid.UUID, uuid.UUID | None]] = []
    try:
        try:
            await _run_drift(sessions, ctx, deployment_id, raised)
        finally:
            # After the drift report, so a slow model cannot hold that up either.
            for alert_id, report_id in raised:
                await _explain(sessions, deployment_id, alert_id, report_id)
    finally:
        await engine.dispose()


async def _explain(
    sessions: async_sessionmaker[AsyncSession],
    deployment_id: uuid.UUID,
    alert_id: uuid.UUID,
    report_id: uuid.UUID | None,
) -> None:
    """Explain one alert; a drift alert's text is also its report's narrative."""
    text = await explain_alert(sessions, alert_id)
    if text is None or report_id is None:
        return
    async with sessions() as session:
        await session.execute(
            update(DriftReport).where(DriftReport.id == report_id).values(narrative_md=text)
        )
        await session.commit()
        project_id = await session.scalar(
            select(Deployment.project_id).where(Deployment.id == deployment_id)
        )
    if project_id is not None:
        await emit(
            None,
            event="deployment.drift",
            project_id=project_id,
            payload={"deployment_id": str(deployment_id)},
            record_activity=False,
        )


async def _run_drift(
    sessions: async_sessionmaker[AsyncSession],
    ctx: JobContext,
    deployment_id: uuid.UUID,
    raised: list[tuple[uuid.UUID, uuid.UUID | None]],
) -> None:
    """`raised` collects the alerts that still need their AI explanation."""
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
        # No older than the repeat window, or a quiet endpoint would be alerted
        # about the same requests again each time that window passes.
        latest_rows = (
            await session.execute(
                select(PredictionLog.inputs, PredictionLog.is_error)
                .where(
                    PredictionLog.deployment_id == deployment_id,
                    PredictionLog.created_at >= datetime.now(UTC) - SUPPRESS_REPEAT_WITHIN,
                )
                .order_by(PredictionLog.created_at.desc())
                .limit(500)
            )
        ).all()
        table = await _baseline(session, deployment)
        project_id = deployment.project_id
        sampling_rate = deployment.sampling_rate

    if sampling_rate <= 0:
        logger.info(
            "deployment %s: sampling rate is 0, so successful requests are not logged "
            "and the input checks cannot run",
            deployment_id,
        )

    # Before the drift checks, which give up without enough successful traffic:
    # a client sending only NaN has none, and is exactly what this is for.
    missing_rate: dict[str, float] = {}
    if table is not None:
        columns, rows, training_missing = table
        live = [(inputs, is_error) for inputs, is_error in latest_rows]
        rules: list[AlertRule | None] = []
        found = missing_shares(live, len(columns), sampling_rate)
        if found is not None:
            shares, requests, samples = found
            missing_rate = {f"feature_{i}": round(v, 4) for i, v in enumerate(shares)}
            rules.append(
                missing_values_rule(columns, training_missing, shares, requests, samples)
            )
        if rows:
            lows = [min(column) for column in zip(*rows, strict=True)]
            highs = [max(column) for column in zip(*rows, strict=True)]
            found = bad_value_shares(
                live,
                len(columns),
                sampling_rate,
                lambda i, value: value is not None and not lows[i] <= value <= highs[i],
            )
            if found is not None:
                rules.append(out_of_range_rule(columns, *found))
        for rule in rules:
            if rule is None:
                continue
            alert_id = await raise_alert(sessions, project_id, deployment_id, rule)
            if alert_id is not None:
                raised.append((alert_id, None))

    if table is None or not table[1]:
        return
    columns, baseline, _ = table
    successful = _flatten_samples(recent_rows)
    # The model accepted these, so another width means the columns are wrong.
    recent = [sample for sample in successful if len(sample) == len(columns)]
    if len(recent) < len(successful):
        logger.warning(
            "deployment %s: %d of %d accepted samples do not match the %d training columns",
            deployment_id,
            len(successful) - len(recent),
            len(successful),
            len(columns),
        )
    if len(recent) < MIN_RECENT:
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
    quality["missing_rate"] = missing_rate
    pred_drift = prediction_drift_report(
        flatten_argmax(prior_predictions),
        flatten_argmax([p for p, is_err in recent_calls if not is_err]),
    )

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
        )
        session.add(report)
        await session.commit()
        report_id = report.id

    if severity != DriftSeverity.ok:
        worst = sorted(
            zip(columns, per_feature.values(), strict=False), key=lambda f: f[1], reverse=True
        )
        alert_id = await raise_alert(
            sessions,
            project_id,
            deployment_id,
            AlertRule(
                kind="Input drift detected",
                title=f"Input drift detected (max PSI {max_psi:.2f})",
                body_md=(
                    "Feature distributions have shifted from the training baseline. "
                    f"Max PSI is {max_psi:.3f}. PSI per feature: "
                    + ", ".join(f"{name} {value:.3f}" for name, value in worst[:10])
                    + "."
                ),
                severity=(
                    AlertSeverity.critical
                    if severity == DriftSeverity.critical
                    else AlertSeverity.warning
                ),
            ),
        )
        if alert_id is not None:
            raised.append((alert_id, report_id))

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
