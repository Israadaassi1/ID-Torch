"""Agent orchestrator (FR-2.3/2.4/2.6, docs/06-ai-agent-spec.md §3).

The loop:
  user message → model turn (streamed) →
    no tool calls          → done
    read-only tool calls   → execute inline, feed results, continue
    any mutating tool call → the WHOLE turn's calls become a Plan;
                             the loop pauses awaiting approval
  approval → execute steps → feed tool_results → model narrates → …

Auto-approve mode (project.settings.auto_approve_agent) still records
the plan for audit, then executes it without pausing.
"""

import asyncio
import contextlib
import json
import logging
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from studio_api import quotas
from studio_api.agent import llm_client
from studio_api.agent.compaction import history_rows, maybe_compact
from studio_api.agent.context import build_context_block
from studio_api.agent.history import request_history
from studio_api.agent.messages import add_message
from studio_api.agent.prompts import system_prompt_for
from studio_api.agent.tools import anthropic_tool_defs, get_tool
from studio_api.errors import ApiError
from studio_api.events.service import publish
from studio_api.models import (
    Conversation,
    MessageRole,
    Plan,
    PlanStatus,
    PlanStep,
    Project,
    StepStatus,
    User,
)

logger = logging.getLogger("studio.agent")

MAX_ITERATIONS = 15

# A plan runs inside an API request. While it does, its process moves
# plans.updated_at forward; one left behind this long has no process.
HEARTBEAT_SECONDS = 15
STALE_AFTER_SECONDS = 300

_OUTCOME_UNKNOWN = (
    "Outcome unknown: the server stopped while this step was running. It was not run "
    "again; check the current state before repeating it."
)
_NOT_RUN = "Not run: the server stopped before reaching this step."


@dataclass
class TurnOutcome:
    status: str  # "completed" | "awaiting_approval" | "error"
    plan_id: uuid.UUID | None = None


def conv_channel(conversation_id: uuid.UUID) -> str:
    return f"conv:{conversation_id}"


async def run_user_turn(
    session: AsyncSession,
    conversation: Conversation,
    user_id: uuid.UUID,
    text: str,
) -> TurnOutcome:
    if not llm_client.is_configured():
        raise ApiError("ai.not_configured", "No AI provider key is configured.", 503)

    await add_message(
        session, conversation.id, MessageRole.user, [{"type": "text", "text": text}]
    )
    if conversation.title == "New conversation":
        conversation.title = text.strip()[:60] or "New conversation"
        session.add(conversation)
    await session.commit()

    return await _loop(session, conversation, user_id)


async def _loop(
    session: AsyncSession, conversation: Conversation, user_id: uuid.UUID
) -> TurnOutcome:
    channel = conv_channel(conversation.id)
    project_id = conversation.project_id
    auto_approve = await _auto_approve_enabled(session, project_id)
    # Read once per turn: a preference toggled mid-turn applies from the next turn.
    user = await session.get(User, user_id)
    system_prompt = system_prompt_for(bool(user and user.learning_mode_default))

    # FR-2.8: checked once per external user turn, not per inner iteration —
    # the threshold check reads the last assistant reply's own input_tokens,
    # which only changes once a NEW assistant reply lands, so re-checking on
    # every inner tool-call round trip within this same turn would just
    # re-trigger against the same stale, already-large number.
    await maybe_compact(session, conversation)

    for _ in range(MAX_ITERATIONS):
        request_messages = await _build_request_messages(session, conversation)

        message_id = uuid.uuid4()
        await publish(channel, "message.start", {"message_id": str(message_id)})

        async def on_text(delta: str, _mid: uuid.UUID = message_id) -> None:
            await publish(channel, "message.delta", {"message_id": str(_mid), "text": delta})

        await quotas.check_ai_quota(session, project_id)
        turn = await llm_client.stream_agent_turn(
            system_prompt, anthropic_tool_defs(), request_messages, on_text=on_text
        )
        await add_message(
            session,
            conversation.id,
            MessageRole.assistant,
            turn.content,
            usage={
                "input_tokens": turn.usage.input_tokens,
                "output_tokens": turn.usage.output_tokens,
            },
        )
        await session.commit()
        await llm_client.record_usage(
            session, turn.usage, "agent_turn", user_id=user_id, project_id=project_id
        )
        await publish(channel, "message.done", {"message_id": str(message_id)})

        tool_uses = [b for b in turn.content if b.get("type") == "tool_use"]
        if turn.stop_reason != "tool_use" or not tool_uses:
            return TurnOutcome(status="completed")

        if any(_is_mutating(b["name"]) for b in tool_uses):
            plan = await _create_plan(session, conversation, tool_uses, auto_approve)
            await publish(
                channel,
                "plan.created",
                {"plan_id": str(plan.id), "auto_approved": auto_approve},
            )
            if not auto_approve:
                return TurnOutcome(status="awaiting_approval", plan_id=plan.id)
            await _execute_plan_steps(session, plan, user_id, approve_all=True)
            continue  # results are in the history; let the model narrate

        # Read-only-only turn: execute inline and continue the loop.
        results = []
        for block in tool_uses:
            results.append(
                await _run_tool(session, project_id, user_id, block, channel)
            )
        await _store_tool_results(session, conversation, results)

    return TurnOutcome(status="error")


def _is_mutating(name: str) -> bool:
    tool = get_tool(name)
    return tool.mutating if tool is not None else True  # unknown → safe default


async def _auto_approve_enabled(session: AsyncSession, project_id: uuid.UUID) -> bool:
    project = await session.get(Project, project_id)
    return bool(project and project.settings.get("auto_approve_agent"))


async def _build_request_messages(
    session: AsyncSession, conversation: Conversation
) -> list[dict[str, Any]]:
    rows = await history_rows(session, conversation)
    messages = request_history(
        [{"role": m.role.value, "content": m.content} for m in rows],
        conversation.compacted_summary,
    )
    # Volatile project digest goes into the LAST user turn, after the cached
    # system/tools prefix (docs/06-ai-agent-spec.md §4). API contract: in a
    # tool-result message the tool_result blocks must come first — append the
    # context after them; in a plain user turn it leads.
    context = await build_context_block(session, conversation.project_id)
    context_block = {"type": "text", "text": context}
    for message in reversed(messages):
        if message["role"] == "user":
            has_tool_results = any(
                b.get("type") == "tool_result" for b in message["content"]
            )
            if has_tool_results:
                message["content"] = [*message["content"], context_block]
            else:
                message["content"] = [context_block, *message["content"]]
            break
    return messages


async def _run_tool(
    session: AsyncSession,
    project_id: uuid.UUID,
    user_id: uuid.UUID,
    block: dict[str, Any],
    channel: str,
) -> dict[str, Any]:
    """Execute one tool_use block → a tool_result block."""
    name, args, use_id = block["name"], dict(block.get("input") or {}), block["id"]
    tool = get_tool(name)
    await publish(channel, "message.tool_use", {"tool": name, "args": args})
    if tool is None:
        return _tool_result(use_id, {"summary": f"unknown tool {name!r}"}, is_error=True)
    try:
        # A session of its own: a tool that fails or rolls back must not poison
        # or expire the plan's objects, and its unfinished writes are dropped.
        async with AsyncSession(
            session.bind, expire_on_commit=False, info=dict(session.info)
        ) as tool_session:
            result = await tool.handler(tool_session, project_id, user_id, args)
    except ApiError as exc:
        result = {"summary": f"{exc.code}: {exc.message}", "error": True}
    except Exception as exc:  # noqa: BLE001 — tool failures are model feedback
        logger.warning("tool failed", extra={"extra_fields": {"tool": name}})
        result = {"summary": f"{type(exc).__name__}: {exc}", "error": True}
    return _tool_result(use_id, result, is_error=bool(result.get("error")))


def _db_text(summary: object) -> str:
    """A summary can quote anything; Postgres refuses NUL."""
    return str(summary or "").replace("\x00", "")


def _tool_result(use_id: str, result: dict[str, Any], is_error: bool) -> dict[str, Any]:
    return {
        "type": "tool_result",
        "tool_use_id": use_id,
        "content": json.dumps(result, default=str),
        "is_error": is_error,
    }


async def _store_tool_results(
    session: AsyncSession, conversation: Conversation, results: list[dict[str, Any]]
) -> None:
    await add_message(session, conversation.id, MessageRole.user, results)
    await session.commit()


async def _create_plan(
    session: AsyncSession,
    conversation: Conversation,
    tool_uses: list[dict[str, Any]],
    auto_approved: bool,
) -> Plan:
    mutating_titles = [b["name"] for b in tool_uses if _is_mutating(b["name"])]
    plan = Plan(
        # Auto-approved plans run at once: nobody else may approve them too.
        status=PlanStatus.executing if auto_approved else PlanStatus.awaiting_approval,
        conversation_id=conversation.id,
        project_id=conversation.project_id,
        title=", ".join(mutating_titles)[:200] or "Plan",
        auto_approved=auto_approved,
    )
    session.add(plan)
    await session.flush()
    for ordinal, block in enumerate(tool_uses, start=1):
        args = dict(block.get("input") or {})
        session.add(
            PlanStep(
                plan_id=plan.id,
                ordinal=ordinal,
                title=_step_title(block["name"], args),
                tool_name=block["name"][:64],
                tool_args=args,
                tool_use_id=block["id"],
                mutating=_is_mutating(block["name"]),
            )
        )
    await session.commit()
    await session.refresh(plan)
    return plan


def _step_title(name: str, args: dict[str, Any]) -> str:
    label = name.replace("_", " ")
    hint = args.get("name") or args.get("run_id") or ""
    return f"{label} {hint}".strip()[:300]


# --- Plan execution -----------------------------------------------------------


async def plan_steps(session: AsyncSession, plan_id: uuid.UUID) -> list[PlanStep]:
    rows = await session.scalars(
        select(PlanStep)
        .where(PlanStep.plan_id == plan_id)
        .order_by(PlanStep.ordinal)
        # As stored now, not as this session may have read them before a claim.
        .execution_options(populate_existing=True)
    )
    return list(rows.all())


async def approve_plan(
    session: AsyncSession,
    plan: Plan,
    user_id: uuid.UUID,
    step_ids: list[uuid.UUID] | None,
) -> TurnOutcome:
    """Execute approved steps (all when step_ids is None), feed results,
    resume the model (FR-2.3 per-step approval)."""
    await _claim_plan(session, plan, PlanStatus.executing)
    await session.commit()
    await _execute_plan_steps(session, plan, user_id, approve_all=step_ids is None,
                              approved_ids=set(step_ids or []))
    conversation = await session.get(Conversation, plan.conversation_id)
    assert conversation is not None
    return await _loop(session, conversation, user_id)


async def _claim_plan(session: AsyncSession, plan: Plan, status: PlanStatus) -> None:
    """Moves a waiting plan on, for one caller only: of two that both read
    awaiting_approval, the UPDATE matches for one. The caller commits."""
    claimed = await session.scalar(
        update(Plan)
        .where(Plan.id == plan.id, Plan.status == PlanStatus.awaiting_approval)
        .values(status=status)
        .returning(Plan.id)
    )
    await session.refresh(plan)
    if claimed is None:
        raise ApiError("plan.not_approved", f"Plan is {plan.status.value}.", 409)


async def reject_plan(
    session: AsyncSession, plan: Plan, user_id: uuid.UUID
) -> TurnOutcome:
    # The claim, the steps and the results commit together.
    await _claim_plan(session, plan, PlanStatus.rejected)
    steps = await plan_steps(session, plan.id)
    results = []
    for step in steps:
        step.status = StepStatus.rejected
        session.add(step)
        results.append(
            _tool_result(
                step.tool_use_id,
                {"summary": "The user declined this action."},
                is_error=True,
            )
        )
    conversation = await session.get(Conversation, plan.conversation_id)
    assert conversation is not None
    await _store_tool_results(session, conversation, results)
    return await _loop(session, conversation, user_id)


async def _execute_plan_steps(
    session: AsyncSession,
    plan: Plan,
    user_id: uuid.UUID,
    approve_all: bool,
    approved_ids: set[uuid.UUID] | None = None,
) -> None:
    async with _heartbeat(session.bind, plan.id):
        await _run_steps(session, plan, user_id, approve_all, approved_ids)


@contextlib.asynccontextmanager
async def _heartbeat(bind: Any, plan_id: uuid.UUID) -> AsyncIterator[None]:
    """Keeps a running plan from looking dead, however long one step takes."""

    async def beat() -> None:
        while True:
            await asyncio.sleep(HEARTBEAT_SECONDS)
            try:
                async with AsyncSession(bind) as session:
                    held = await session.scalar(_touch(plan_id))
                    await session.commit()
            except Exception:  # noqa: BLE001 — the next beat may get through
                logger.warning("plan heartbeat failed", exc_info=True)
                continue
            if held is None:
                return

    task = asyncio.create_task(beat())
    try:
        yield
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


def _touch(plan_id: uuid.UUID) -> Any:
    return (
        update(Plan)
        .where(Plan.id == plan_id, Plan.status == PlanStatus.executing)
        .values(updated_at=func.clock_timestamp())
        .returning(Plan.id)
        .execution_options(synchronize_session=False)
    )


async def _hold(session: AsyncSession, plan_id: uuid.UUID) -> None:
    """Opens every transaction that writes for a running plan. It locks the row,
    so recovery cannot slip in before the commit, and it refuses a plan that
    recovery has already closed."""
    if await session.scalar(_touch(plan_id)) is None:
        await session.rollback()
        raise ApiError(
            "plan.interrupted",
            "This plan was closed as interrupted while it was still running.",
            409,
        )


async def _run_steps(
    session: AsyncSession,
    plan: Plan,
    user_id: uuid.UUID,
    approve_all: bool,
    approved_ids: set[uuid.UUID] | None,
) -> None:
    channel = conv_channel(plan.conversation_id)
    plan_id = plan.id
    steps = await plan_steps(session, plan_id)
    results: list[dict[str, Any]] = []
    failed = False
    for step in steps:
        approved = approve_all or (approved_ids is not None and step.id in approved_ids)
        # Read-only steps ride along with the plan and always execute.
        if not step.mutating:
            approved = True
        if failed or not approved:
            await _hold(session, plan_id)
            step.status = StepStatus.skipped if failed else StepStatus.rejected
            session.add(step)
            await session.commit()
            summary = (
                "Skipped because an earlier step failed."
                if failed
                else "The user declined this step."
            )
            results.append(_tool_result(step.tool_use_id, {"summary": summary}, is_error=True))
            await _publish_step(channel, plan_id, step)
            continue

        await _hold(session, plan_id)
        step.status = StepStatus.running
        session.add(step)
        await session.commit()
        await _publish_step(channel, plan_id, step)

        block = {"id": step.tool_use_id, "name": step.tool_name, "input": step.tool_args}
        result_block = await _run_tool(session, plan.project_id, user_id, block, channel)
        payload = json.loads(str(result_block["content"]))
        await _hold(session, plan_id)
        if result_block["is_error"]:
            step.status = StepStatus.failed
            step.error = _db_text(payload.get("summary"))
            failed = True
        else:
            step.status = StepStatus.succeeded
            step.result_summary = _db_text(payload.get("summary"))
            step.result_refs = payload.get("refs")
        session.add(step)
        await session.commit()
        await _publish_step(channel, plan_id, step)
        results.append(result_block)

    conversation = await session.get(Conversation, plan.conversation_id)
    assert conversation is not None
    # The final status and the results commit together: a plan that reads as
    # finished always has them.
    await _hold(session, plan_id)
    plan.status = PlanStatus.failed if failed else PlanStatus.completed
    session.add(plan)
    await _store_tool_results(session, conversation, results)


# --- Plans whose process died -------------------------------------------------


async def recover_stale_plans(
    bind: AsyncEngine | Any, conversation_id: uuid.UUID | None = None
) -> int:
    """Closes plans left `executing` by a process that is gone. Nothing is run
    again. Safe to call from several processes at once."""
    stale = [
        Plan.status == PlanStatus.executing,
        Plan.updated_at < func.clock_timestamp() - timedelta(seconds=STALE_AFTER_SECONDS),
    ]
    if conversation_id is not None:
        stale.append(Plan.conversation_id == conversation_id)
    async with AsyncSession(bind, expire_on_commit=False) as session:
        ids = (await session.scalars(select(Plan.id).where(*stale))).all()
        await session.commit()
        recovered = 0
        for plan_id in ids:
            # Matches for one caller only, and not at all if a heartbeat got in.
            conv_id = await session.scalar(
                update(Plan)
                .where(Plan.id == plan_id, *stale)
                .values(status=PlanStatus.failed)
                .returning(Plan.conversation_id)
                .execution_options(synchronize_session=False)
            )
            if conv_id is None:
                await session.commit()
                continue
            await _close_interrupted(session, plan_id, conv_id)
            recovered += 1
    return recovered


async def _close_interrupted(
    session: AsyncSession, plan_id: uuid.UUID, conversation_id: uuid.UUID
) -> None:
    steps = await plan_steps(session, plan_id)
    results, lines, changed = [], [], []
    for step in steps:
        if step.status == StepStatus.running:
            step.status, step.error = StepStatus.failed, _OUTCOME_UNKNOWN
            changed.append(step)
        elif step.status == StepStatus.pending:
            step.status, step.result_summary = StepStatus.skipped, _NOT_RUN
            changed.append(step)
        summary, is_error = _stored_outcome(step)
        payload: dict[str, Any] = {"summary": summary}
        if step.result_refs:
            payload["refs"] = step.result_refs
        results.append(_tool_result(step.tool_use_id, payload, is_error=is_error))
        lines.append(f"- {step.title}: {summary}")

    if all(s.status in (StepStatus.succeeded, StepStatus.rejected) for s in steps):
        await session.execute(
            update(Plan)
            .where(Plan.id == plan_id)
            .values(status=PlanStatus.completed)
            .execution_options(synchronize_session=False)
        )
    await add_message(session, conversation_id, MessageRole.user, results)
    note = "The server stopped while this plan was running. Nothing was run again.\n"
    message = await add_message(
        session,
        conversation_id,
        MessageRole.assistant,
        [{"type": "text", "text": note + "\n".join(lines)}],
    )
    await session.commit()

    channel = conv_channel(conversation_id)
    for step in changed:
        await _publish_step(channel, plan_id, step)
    await publish(channel, "message.created", {"message_id": str(message.id)})


def _stored_outcome(step: PlanStep) -> tuple[str, bool]:
    """What a step's row still says about it: (summary, is it an error)."""
    if step.status == StepStatus.succeeded:
        return step.result_summary or "Succeeded.", False
    if step.status == StepStatus.failed:
        return step.error or "Failed.", True
    if step.status == StepStatus.rejected:
        return "The user declined this step.", True
    return step.result_summary or "Skipped because an earlier step failed.", True


async def _publish_step(channel: str, plan_id: uuid.UUID, step: PlanStep) -> None:
    await publish(
        channel,
        "plan.step_update",
        {
            "plan_id": str(plan_id),
            "step_id": str(step.id),
            "status": step.status.value,
            "result_summary": step.result_summary,
        },
    )
