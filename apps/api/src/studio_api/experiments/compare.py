"""Run comparison (FR-8.2/8.3): config diff, metric deltas, and an
AI narrative that names the changed hyperparameter and reads the curves
for overfitting. The diff/deltas are computed deterministically; the
narrative is key-gated (degrade mode returns diff + deltas alone)."""

import uuid
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api import quotas
from studio_api.agent import llm_client
from studio_api.experiments.significance import (
    SignificanceResult,
    compute_significance,
    group_by_config,
)
from studio_api.models import Run, RunMetric


class ConfigDiff(BaseModel):
    key: str
    values: dict[str, Any]  # run_id -> value; absent keys omitted


class MetricDelta(BaseModel):
    key: str  # "split/name"
    finals: dict[str, float]  # run_id -> final value


class ComparisonNarrative(BaseModel):
    summary: str = Field(description="2-3 sentences: which run performed better and the "
                         "most likely reason, grounded in the diffs and deltas")
    changed_hyperparameters: list[str] = Field(
        description="The config keys that differ across the runs"
    )
    overfitting_notes: str = Field(
        description="Assessment of train/val gaps per run, or 'not enough data'"
    )


class ComparisonResult(BaseModel):
    run_ids: list[uuid.UUID]
    config_diff: list[ConfigDiff]
    metric_deltas: list[MetricDelta]
    narrative: ComparisonNarrative | None
    # FR-8.3: only populated when the compared runs split into exactly two
    # config-identical-except-seed groups with >=3 seeds each — otherwise
    # there's no sound basis for a significance claim (see significance.py).
    significance: list[SignificanceResult]


async def _final_metrics(session: AsyncSession, run_id: uuid.UUID) -> dict[str, float]:
    rows = (
        await session.execute(
            select(RunMetric.split, RunMetric.name, RunMetric.step, RunMetric.value)
            .where(RunMetric.run_id == run_id)
            .order_by(RunMetric.step)
        )
    ).all()
    finals: dict[str, float] = {}
    for split, name, _step, value in rows:
        finals[f"{split}/{name}"] = value  # last write wins (ordered by step)
    return finals


def compute_config_diff(runs: list[Run]) -> list[ConfigDiff]:
    all_keys: set[str] = set()
    for run in runs:
        all_keys.update(run.config.keys())
    diffs: list[ConfigDiff] = []
    for key in sorted(all_keys):
        values = {str(r.id): r.config.get(key) for r in runs}
        distinct = {str(v) for v in values.values()}
        if len(distinct) > 1:  # only keys that actually differ
            diffs.append(ConfigDiff(key=key, values=values))
    return diffs


SYSTEM_PROMPT = """You are the experiment analyst inside PyTorch Studio AI, comparing \
training runs for the user.

Rules:
- Ground every statement in the config diff and metric deltas provided. Do not invent \
metrics or hyperparameters not present.
- Name the specific hyperparameter(s) that changed and connect them to the metric \
differences you observe.
- For overfitting, compare train vs val metrics per run; if there aren't both, say so \
rather than guessing.
- Be concise and concrete."""


def build_context(
    runs: list[Run], diffs: list[ConfigDiff], deltas: list[MetricDelta]
) -> str:
    import json

    payload = {
        "runs": [
            {"run_id": str(r.id), "name": r.name, "status": r.status.value,
             "best_metric": r.best_metric}
            for r in runs
        ],
        "config_diff": [d.model_dump() for d in diffs],
        "metric_deltas": [d.model_dump() for d in deltas],
    }
    return (
        "Compare these runs.\n\n<comparison_data>\n"
        + json.dumps(payload, indent=1, default=str)
        + "\n</comparison_data>"
    )


async def compare_runs(
    session: AsyncSession, project_id: uuid.UUID, run_ids: list[uuid.UUID]
) -> ComparisonResult:
    runs: list[Run] = []
    for run_id in run_ids:
        run = await session.get(Run, run_id)
        if run is None or run.project_id != project_id:
            from studio_api.errors import ApiError

            raise ApiError("resource.not_found", f"Run {run_id} not found.", 404)
        runs.append(run)

    diffs = compute_config_diff(runs)

    finals_by_run = {str(r.id): await _final_metrics(session, r.id) for r in runs}
    metric_keys: set[str] = set()
    for finals in finals_by_run.values():
        metric_keys.update(finals.keys())
    deltas = [
        MetricDelta(
            key=key,
            finals={rid: finals[key] for rid, finals in finals_by_run.items() if key in finals},
        )
        for key in sorted(metric_keys)
    ]

    narrative: ComparisonNarrative | None = None
    if llm_client.is_configured() and await quotas.ai_quota_ok(session, project_id):
        narrative, usage = await llm_client.generate_structured(
            ComparisonNarrative,
            system=SYSTEM_PROMPT,
            user_content=build_context(runs, diffs, deltas),
        )
        await llm_client.record_usage(session, usage, "run_comparison", project_id=project_id)

    significance = compute_significance(group_by_config(runs), finals_by_run)

    return ComparisonResult(
        run_ids=run_ids,
        config_diff=diffs,
        metric_deltas=deltas,
        narrative=narrative,
        significance=significance,
    )
