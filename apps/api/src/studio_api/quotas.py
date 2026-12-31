"""Per-project quotas (NFR-7, docs/01-srs.md §NFR-7): AI tokens/day, storage,
and training compute per day. Server-enforced, project-scoped, configured via
the same `project.settings` JSONB blob and merge-update path R5.2 already
built (`projects/service.py::update_project_settings`) — a quota key a client
never sets is simply absent, and `None`/0/negative always means unlimited, so
every existing project is unaffected until an admin opts in.

Each check reads usage recorded *before* the call/upload/run being gated, not
including it — the AI-token check in particular is a soft cap: a call's real
cost isn't known until the response returns, so one call can push slightly
over budget, but the next one is refused. This mirrors every other
approximate-by-design check in this codebase (PSI/KS drift thresholds,
Welch's-test significance) rather than pretending to an exactness the data
doesn't support.
"""

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.errors import ApiError
from studio_api.models import (
    AiUsage,
    Artifact,
    Dataset,
    DatasetVersion,
    Job,
    Project,
    RegistryModel,
    RegistryVersion,
    Run,
)

# Keys read from project.settings; written by the same PATCH
# /projects/{id}/settings endpoint as auto_approve_agent/require_prod_approval.
AI_TOKENS_PER_DAY = "quota_ai_tokens_per_day"
STORAGE_BYTES = "quota_storage_bytes"
TRAINING_MINUTES_PER_DAY = "quota_training_minutes_per_day"

QUOTA_KEYS = (AI_TOKENS_PER_DAY, STORAGE_BYTES, TRAINING_MINUTES_PER_DAY)


def _today_start() -> datetime:
    return datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)


async def _quota(session: AsyncSession, project_id: uuid.UUID, key: str) -> int | None:
    settings = await session.scalar(select(Project.settings).where(Project.id == project_id))
    if not settings:
        return None
    value = settings.get(key)
    # A client could in principle PATCH a non-numeric value in; treat anything
    # that isn't a positive number the same as "not set" rather than raising
    # deep inside an unrelated request.
    if not isinstance(value, int | float) or isinstance(value, bool) or value <= 0:
        return None
    return int(value)


async def ai_quota_ok(session: AsyncSession, project_id: uuid.UUID | None) -> bool:
    """True unless the project has a configured daily AI-token quota that
    today's recorded usage already meets or exceeds. `project_id=None` (no
    project context, e.g. the shared, cached-forever layer-explainer
    fallback) is always ok — there is nothing to attribute spend to."""
    if project_id is None:
        return True
    quota = await _quota(session, project_id, AI_TOKENS_PER_DAY)
    if quota is None:
        return True
    spent = await session.scalar(
        select(func.coalesce(func.sum(AiUsage.input_tokens + AiUsage.output_tokens), 0)).where(
            AiUsage.project_id == project_id, AiUsage.created_at >= _today_start()
        )
    )
    return (spent or 0) < quota


async def check_ai_quota(session: AsyncSession, project_id: uuid.UUID | None) -> None:
    """Call immediately before any paid `llm_client.generate_structured` /
    `stream_agent_turn` call that has no non-AI fallback — raises so the
    caller's request fails with a clear quota error instead of an opaque
    provider error. Call sites that already degrade gracefully when AI isn't
    configured (a narrative left `None`, a rule-based diagnosis, a template
    fallback) should use `ai_quota_ok` instead and fold it into that same
    gate, the same way they already fold in `llm_client.is_configured()`."""
    if not await ai_quota_ok(session, project_id):
        assert project_id is not None  # ai_quota_ok is always True when it is
        quota = await _quota(session, project_id, AI_TOKENS_PER_DAY)
        raise ApiError(
            "quota.ai_tokens_exceeded",
            f"This project's daily AI token quota ({quota:,}) is used up for today. "
            "It resets at midnight UTC.",
            429,
        )


async def check_storage_quota(
    session: AsyncSession, project_id: uuid.UUID, additional_bytes: int = 0
) -> None:
    """Call before accepting a dataset upload, training checkpoint, or
    registry version that would add `additional_bytes` of object storage."""
    quota = await _quota(session, project_id, STORAGE_BYTES)
    if quota is None:
        return
    artifact_total = await session.scalar(
        select(func.coalesce(func.sum(Artifact.size_bytes), 0)).where(
            Artifact.project_id == project_id
        )
    )
    dataset_total = await session.scalar(
        select(func.coalesce(func.sum(DatasetVersion.size_bytes), 0))
        .join(Dataset, Dataset.id == DatasetVersion.dataset_id)
        .where(Dataset.project_id == project_id)
    )
    registry_total = await session.scalar(
        select(func.coalesce(func.sum(RegistryVersion.size_bytes), 0))
        .join(RegistryModel, RegistryModel.id == RegistryVersion.registry_model_id)
        .where(RegistryModel.project_id == project_id)
    )
    used = (artifact_total or 0) + (dataset_total or 0) + (registry_total or 0)
    if used + additional_bytes > quota:
        raise ApiError(
            "quota.storage_exceeded",
            f"This project's storage quota ({quota:,} bytes) would be exceeded "
            f"by this upload ({used:,} used, {additional_bytes:,} requested).",
            429,
        )


async def _training_minutes(session: AsyncSession, project_id: uuid.UUID) -> float:
    """Today's runs, plus today's sweeps. A sweep is timed by its job (trials
    have no times of their own), so failed and cancelled trials count, as do the
    data download and summary around them. A promoted run is a Run of its own."""
    since = _today_start()
    now = datetime.now(UTC)
    spans: list[Any] = []
    for query in (
        select(Run.started_at, Run.finished_at).where(
            Run.project_id == project_id, Run.started_at >= since
        ),
        select(Job.started_at, Job.finished_at).where(
            Job.project_id == project_id,
            Job.kind == "training.hpo_study",
            Job.started_at >= since,
        ),
    ):
        spans += (await session.execute(query)).all()
    return float(sum(((end or now) - start).total_seconds() / 60 for start, end in spans))


async def check_training_quota(session: AsyncSession, project_id: uuid.UUID) -> None:
    """Call before launching a new run or sweep. Stands in for GPU-hours (NFR-7) —
    this platform's trainers are CPU-only today (R2.5 deferred, see
    docs/11-remaining-roadmap.md §6) — wall-clock minutes is the meaningful
    unit until GPU time needs separate accounting; the key name
    (`quota_training_minutes_per_day`) is chosen to keep working unchanged
    once it does."""
    quota = await _quota(session, project_id, TRAINING_MINUTES_PER_DAY)
    if quota is None:
        return
    if await _training_minutes(session, project_id) >= quota:
        raise ApiError(
            "quota.training_exceeded",
            f"This project's daily training-time quota ({quota} min) is used up "
            "for today. It resets at midnight UTC.",
            429,
        )


async def usage_summary(session: AsyncSession, project_id: uuid.UUID) -> dict[str, dict[str, Any]]:
    """Today's usage + configured quota for each dimension, for the project
    usage UI. `quota: None` means unlimited."""
    settings = await session.scalar(select(Project.settings).where(Project.id == project_id)) or {}

    since = _today_start()
    ai_spent = (
        await session.scalar(
            select(func.coalesce(func.sum(AiUsage.input_tokens + AiUsage.output_tokens), 0)).where(
                AiUsage.project_id == project_id, AiUsage.created_at >= since
            )
        )
        or 0
    )
    artifact_total = (
        await session.scalar(
            select(func.coalesce(func.sum(Artifact.size_bytes), 0)).where(
                Artifact.project_id == project_id
            )
        )
        or 0
    )
    dataset_total = (
        await session.scalar(
            select(func.coalesce(func.sum(DatasetVersion.size_bytes), 0))
            .join(Dataset, Dataset.id == DatasetVersion.dataset_id)
            .where(Dataset.project_id == project_id)
        )
        or 0
    )
    registry_total = (
        await session.scalar(
            select(func.coalesce(func.sum(RegistryVersion.size_bytes), 0))
            .join(RegistryModel, RegistryModel.id == RegistryVersion.registry_model_id)
            .where(RegistryModel.project_id == project_id)
        )
        or 0
    )
    storage_used = artifact_total + dataset_total + registry_total
    training_minutes = await _training_minutes(session, project_id)

    def _dim(used: float, key: str) -> dict[str, Any]:
        raw = settings.get(key)
        if isinstance(raw, int | float) and not isinstance(raw, bool) and raw > 0:
            return {"used": used, "quota": int(raw)}
        return {"used": used, "quota": None}

    return {
        "ai_tokens_per_day": _dim(ai_spent, AI_TOKENS_PER_DAY),
        "storage_bytes": _dim(storage_used, STORAGE_BYTES),
        "training_minutes_per_day": _dim(training_minutes, TRAINING_MINUTES_PER_DAY),
    }
