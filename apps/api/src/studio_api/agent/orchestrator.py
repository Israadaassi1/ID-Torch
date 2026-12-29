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

import json
import logging
import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select, tuple_, update
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api import quotas
from studio_api.agent import llm_client
from studio_api.agent.compaction import maybe_compact
from studio_api.agent.context import build_context_block
from studio_api.agent.history import request_history
from studio_api.agent.messages import add_message
from studio_api.agent.prompts import system_prompt_for
from studio_api.agent.tools import anthropic_tool_defs, get_tool
from studio_api.errors import ApiError
from studio_api.events.service import publish
from studio_api.models import (
    Conversation,
    Message,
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
    query = select(Message).where(Message.conversation_id == conversation.id)
    if conversation.compacted_through_id is not None:
        # "After the cutoff" by the key the rows are ordered by. Ids alone do
        # not say: a uuid7 goes backwards when the clock does.
        cutoff = await session.get(Message, conversation.compacted_through_id)
        if cutoff is not None:
            query = query.where(
                tuple_(Message.created_at, Message.id) > (cutoff.created_at, cutoff.id)
            )
    rows = (await session.scalars(query.order_by(Message.created_at, Message.id))).all()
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
    channel = conv_channel(plan.conversation_id)
    steps = await plan_steps(session, plan.id)
    results: list[dict[str, Any]] = []
    failed = False
    for step in steps:
        approved = approve_all or (approved_ids is not None and step.id in approved_ids)
        # Read-only steps ride along with the plan and always execute.
        if not step.mutating:
            approved = True
        if failed or not approved:
            step.status = StepStatus.skipped if failed else StepStatus.rejected
            session.add(step)
            await session.commit()
            summary = (
                "Skipped because an earlier step failed."
                if failed
                else "The user declined this step."
            )
            results.append(_tool_result(step.tool_use_id, {"summary": summary}, is_error=True))
            await _publish_step(channel, plan, step)
            continue

        step.status = StepStatus.running
        session.add(step)
        await session.commit()
        await _publish_step(channel, plan, step)

        block = {"id": step.tool_use_id, "name": step.tool_name, "input": step.tool_args}
        result_block = await _run_tool(session, plan.project_id, user_id, block, channel)
        payload = json.loads(str(result_block["content"]))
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
        await _publish_step(channel, plan, step)
        results.append(result_block)

    plan.status = PlanStatus.failed if failed else PlanStatus.completed
    session.add(plan)
    await session.commit()

    conversation = await session.get(Conversation, plan.conversation_id)
    assert conversation is not None
    await _store_tool_results(session, conversation, results)


async def _publish_step(channel: str, plan: Plan, step: PlanStep) -> None:
    await publish(
        channel,
        "plan.step_update",
        {
            "plan_id": str(plan.id),
            "step_id": str(step.id),
            "status": step.status.value,
            "result_summary": step.result_summary,
        },
    )
