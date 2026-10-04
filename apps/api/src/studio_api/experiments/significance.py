"""Statistical significance across seeded reruns (FR-8.3).

When a comparison's runs split into exactly two config-identical-except-seed
groups with >=3 seeds each, a metric difference between them could be real
or could just be seed noise — Welch's two-sample t-test (unequal variances
assumed, the safer default since independent reruns rarely share variance)
answers which. Implemented from the stdlib alone (the regularized
incomplete beta function via a continued fraction, the standard approach —
see Numerical Recipes), not scipy: cross-checked against
`scipy.stats.ttest_ind(..., equal_var=False)` while writing this (exact
match to 6 decimal places on every finite case; scipy itself returns nan on
a zero-variance edge case this implementation handles sensibly instead)."""

import json
import math

from pydantic import BaseModel

from studio_api.models import Run

SIGNIFICANCE_ALPHA = 0.05
MIN_SEEDS = 3


def group_by_config(runs: list[Run]) -> dict[str, list[Run]]:
    """Groups runs whose config is identical except for `seed` — each group
    is multiple seeded reruns of the same configuration. The key is a
    stable JSON string (sortable, hashable, legible in tests) rather than a
    frozenset, since config values can themselves be nested dicts/lists."""
    groups: dict[str, list[Run]] = {}
    for run in runs:
        without_seed = {k: v for k, v in run.config.items() if k != "seed"}
        key = json.dumps(without_seed, sort_keys=True, default=str)
        groups.setdefault(key, []).append(run)
    return groups


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Lentz's method,
    as in Numerical Recipes' betacf)."""
    maxit, eps, fpmin = 200, 3e-16, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, maxit + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_beta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(ln_beta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _t_cdf(t: float, df: float) -> float:
    """CDF of Student's t distribution at t, with df degrees of freedom."""
    x = df / (df + t * t)
    p = 0.5 * _betai(df / 2.0, 0.5, x)
    return 1.0 - p if t > 0 else p


def welch_t_test(a: list[float], b: list[float]) -> tuple[float, float]:
    """Welch's two-sample t-test. Returns (t_statistic, two_tailed_p_value).
    Zero variance on both sides (identical values — scipy returns nan here)
    is treated as no detectable difference: t=0, p=1."""
    n1, n2 = len(a), len(b)
    mean1, mean2 = sum(a) / n1, sum(b) / n2
    var1 = sum((x - mean1) ** 2 for x in a) / (n1 - 1)
    var2 = sum((x - mean2) ** 2 for x in b) / (n2 - 1)
    se = math.sqrt(var1 / n1 + var2 / n2)
    if se == 0:
        return 0.0, 1.0
    t_stat = (mean1 - mean2) / se
    df = (var1 / n1 + var2 / n2) ** 2 / (
        (var1 / n1) ** 2 / (n1 - 1) + (var2 / n2) ** 2 / (n2 - 1)
    )
    p_value = 2 * (1 - _t_cdf(abs(t_stat), df))
    return t_stat, min(1.0, max(0.0, p_value))


class SignificanceResult(BaseModel):
    key: str  # "split/name"
    group_a_mean: float
    group_b_mean: float
    p_value: float
    significant: bool


def compute_significance(
    groups: dict[str, list[Run]], finals_by_run: dict[str, dict[str, float]]
) -> list[SignificanceResult]:
    """Only fires for exactly two config variants with >=3 seeds each —
    anything else (one variant, more than two, or too few seeds) has no
    sound basis for a significance claim, so this returns [] rather than a
    misleading number."""
    if len(groups) != 2:
        return []
    runs_a, runs_b = groups.values()
    if len(runs_a) < MIN_SEEDS or len(runs_b) < MIN_SEEDS:
        return []

    metric_keys: set[str] = set()
    for run in [*runs_a, *runs_b]:
        metric_keys.update(finals_by_run.get(str(run.id), {}).keys())

    results: list[SignificanceResult] = []
    for key in sorted(metric_keys):
        a_values = [
            finals_by_run[str(r.id)][key] for r in runs_a if key in finals_by_run.get(str(r.id), {})
        ]
        b_values = [
            finals_by_run[str(r.id)][key] for r in runs_b if key in finals_by_run.get(str(r.id), {})
        ]
        if len(a_values) < MIN_SEEDS or len(b_values) < MIN_SEEDS:
            continue
        _, p_value = welch_t_test(a_values, b_values)
        results.append(
            SignificanceResult(
                key=key,
                group_a_mean=sum(a_values) / len(a_values),
                group_b_mean=sum(b_values) / len(b_values),
                p_value=round(p_value, 4),
                significant=p_value < SIGNIFICANCE_ALPHA,
            )
        )
    return results
