"""NL experiment search (FR-8.4): the AI translates a natural-language
question into a structured filter, which is executed server-side against
runs (never free SQL from the model — safety, docs/06-ai-agent-spec.md §5)."""

import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api import quotas
from studio_api.agent import llm_client
from studio_api.errors import ApiError
from studio_api.models import Run, RunStatus

# Config keys the filter is allowed to reference (allowlist — no arbitrary keys).
FILTERABLE_CONFIG = {"lr", "epochs", "batch_size", "val_fraction", "task"}
Op = Literal["eq", "ne", "lt", "lte", "gt", "gte"]


class Condition(BaseModel):
    field: str = Field(
        description="One of: status, name, best_value, or config.<key> where key is "
        "one of lr, epochs, batch_size, val_fraction, task"
    )
    op: Op
    value: Any


class NlQuery(BaseModel):
    """Structured translation of the user's question."""

    conditions: list[Condition] = Field(
        description="AND-combined filters. Empty list means 'all runs'."
    )


SYSTEM_PROMPT = """You translate a natural-language question about training runs into a \
structured filter for PyTorch Studio AI. Output only the filter.

Available fields:
- status: one of queued, starting, running, succeeded, failed, stopped (use op eq/ne)
- name: run name substring (use op eq for 'contains')
- best_value: the run's best metric value, a number (lt/lte/gt/gte/eq)
- config.lr, config.epochs, config.batch_size, config.val_fraction: numbers
- config.task: 'classification' or 'regression'

Combine conditions with AND. If the question doesn't map to a field, return no \
conditions. Never invent fields outside this list."""


def _op(actual: Any, op: str, expected: Any) -> bool:
    try:
        if op == "eq":
            return bool(actual == expected) if _isnum(expected) else str(actual) == str(expected)
        if op == "ne":
            return bool(actual != expected)
        if actual is None:
            return False
        if op == "lt":
            return bool(actual < expected)
        if op == "lte":
            return bool(actual <= expected)
        if op == "gt":
            return bool(actual > expected)
        if op == "gte":
            return bool(actual >= expected)
    except TypeError:
        return False
    return False


def _isnum(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def _field_value(run: Run, field: str) -> Any:
    if field == "status":
        return run.status.value
    if field == "name":
        return run.name
    if field == "best_value":
        return (run.best_metric or {}).get("value")
    if field.startswith("config."):
        key = field.split(".", 1)[1]
        if key not in FILTERABLE_CONFIG:
            return None
        return run.config.get(key)
    return None


def matches(run: Run, query: NlQuery) -> bool:
    for cond in query.conditions:
        actual = _field_value(run, cond.field)
        if cond.field == "name" and cond.op == "eq":
            # 'name eq X' means contains, per the prompt.
            if actual is None or str(cond.value).lower() not in str(actual).lower():
                return False
            continue
        if cond.field == "status" and cond.op == "eq" and cond.value not in {
            s.value for s in RunStatus
        }:
            return False
        if not _op(actual, cond.op, cond.value):
            return False
    return True


async def nl_search(
    session: AsyncSession, project_id: uuid.UUID, question: str
) -> tuple[NlQuery, list[Run]]:
    if not llm_client.is_configured():
        raise ApiError("ai.not_configured", "Natural-language search needs an AI key.", 503)
    await quotas.check_ai_quota(session, project_id)
    query, usage = await llm_client.generate_structured(
        NlQuery,
        system=SYSTEM_PROMPT,
        user_content=f"Question: {question}",
    )
    await llm_client.record_usage(session, usage, "nl_search", project_id=project_id)

    runs = (
        await session.scalars(
            select(Run).where(Run.project_id == project_id).order_by(Run.created_at.desc())
        )
    ).all()
    return query, [r for r in runs if matches(r, query)]
