"""Plans whose API process died. A death is a cancelled task: nothing after the
await it was on runs. Time is passed by moving plans.updated_at back."""

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from helpers import make_project, make_user
from studio_api.agent import orchestrator, scheduler
from studio_api.agent.tools import get_tool
from studio_api.db import get_engine
from studio_api.errors import ApiError
from studio_api.jobs.celery_app import celery_app
from studio_api.models import Message, Plan, PlanStatus, PlanStep, StepStatus
from test_agent import scripted_llm, start_conversation, text_turn, tool_turn  # noqa: F401

sessions = lambda: async_sessionmaker(get_engine(), expire_on_commit=False)()  # noqa: E731


class Waiting:
    """A plan of three steps, proposed and not yet approved."""

    def __init__(self, user: dict[str, Any], conversation_id: str, plan_id: str) -> None:
        self.user = user
        self.conversation_id = uuid.UUID(conversation_id)
        self.plan_id = uuid.UUID(plan_id)

    async def approve(self) -> None:
        async with sessions() as session:
            plan = await session.get(Plan, self.plan_id)
            assert plan is not None
            await orchestrator.approve_plan(session, plan, uuid.UUID(self.user["id"]), None)

    async def state(self) -> tuple[PlanStatus, list[PlanStep], list[Message]]:
        async with sessions() as session:
            plan = await session.get(Plan, self.plan_id)
            assert plan is not None
            steps = await orchestrator.plan_steps(session, self.plan_id)
            messages = await session.scalars(
                select(Message)
                .where(Message.conversation_id == self.conversation_id)
                .order_by(Message.created_at, Message.id)
            )
            return PlanStatus(plan.status), steps, list(messages.all())

    async def age(self) -> None:
        async with sessions() as session:
            await session.execute(
                update(Plan)
                .where(Plan.id == self.plan_id)
                .values(updated_at=datetime.now(UTC) - timedelta(hours=1))
            )
            await session.commit()

    async def silent_for(self) -> timedelta:
        async with sessions() as session:
            plan = await session.get(Plan, self.plan_id)
            assert plan is not None
            return datetime.now(UTC) - plan.updated_at


async def _waiting(client: httpx.AsyncClient, llm: dict[str, Any]) -> Waiting:
    user = await make_user(client, "rec")
    pid = await make_project(client, user)
    conv = await start_conversation(client, user["headers"], pid)
    llm["queue"] = [tool_turn([("create_model", {"name": n}) for n in ("a", "b", "c")])]
    r = await client.post(
        f"/api/v1/conversations/{conv}/messages",
        json={"content": "make three"},
        headers=user["headers"],
    )
    assert r.json()["status"] == "awaiting_approval", r.text
    return Waiting(user, conv, r.json()["plan"]["id"])


class Tool:
    """Stands in for create_model: holds at call number `hold_at`."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, hold_at: int) -> None:
        self.calls: list[str] = []
        self.holding = asyncio.Event()
        self.release = asyncio.Event()
        self.hold_at = hold_at

        async def handler(
            session: AsyncSession, project_id: uuid.UUID, actor: uuid.UUID, args: dict[str, Any]
        ) -> dict[str, Any]:
            self.calls.append(args["name"])
            if len(self.calls) == self.hold_at:
                self.holding.set()
                await self.release.wait()
            return {"summary": f"made {args['name']}", "refs": {"model_id": args["name"]}}

        tool = get_tool("create_model")
        assert tool is not None
        monkeypatch.setattr(tool, "handler", handler)


async def _die_during(plan: Waiting, tool: Tool) -> None:
    task = asyncio.create_task(plan.approve())
    await asyncio.wait_for(tool.holding.wait(), 30)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def _results(messages: list[Message]) -> list[dict[str, Any]]:
    return [b for m in messages for b in m.content if b["type"] == "tool_result"]


async def test_a_step_in_flight_is_outcome_unknown_and_nothing_runs_again(
    client: httpx.AsyncClient,
    scripted_llm: dict[str, Any],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool = Tool(monkeypatch, hold_at=2)
    async with client:
        plan = await _waiting(client, scripted_llm)
        await _die_during(plan, tool)
        await plan.age()

        both = await asyncio.gather(
            orchestrator.recover_stale_plans(get_engine(), plan.conversation_id),
            orchestrator.recover_stale_plans(get_engine(), plan.conversation_id),
        )
        assert sorted(both) == [0, 1]

        status, steps, messages = await plan.state()
        assert status == PlanStatus.failed
        assert [s.status for s in steps] == [
            StepStatus.succeeded,
            StepStatus.failed,
            StepStatus.skipped,
        ]
        assert steps[0].result_summary == "made a"
        assert "Outcome unknown" in (steps[1].error or "")
        results = _results(messages)
        assert [r["tool_use_id"] for r in results] == [s.tool_use_id for s in steps]
        assert "made a" in results[0]["content"] and not results[0]["is_error"]
        assert "Outcome unknown" in results[1]["content"] and results[1]["is_error"]
        assert "Not run" in results[2]["content"]
        assert messages[-1].role == "assistant"
        assert "server stopped" in messages[-1].content[0]["text"]

        # The conversation still works, and nothing was executed a second time.
        scripted_llm["queue"] = [text_turn("I see.")]
        r = await client.post(
            f"/api/v1/conversations/{plan.conversation_id}/messages",
            json={"content": "what happened?"},
            headers=plan.user["headers"],
        )
        assert r.status_code == 200, r.text
        assert tool.calls == ["a", "b"]


async def test_death_between_the_claim_and_the_first_step(
    client: httpx.AsyncClient, scripted_llm: dict[str, Any]  # noqa: F811
) -> None:
    async with client:
        plan = await _waiting(client, scripted_llm)
        await plan.age()  # it waited an hour for approval
        async with sessions() as session:
            row = await session.get(Plan, plan.plan_id)
            assert row is not None
            await orchestrator._claim_plan(session, row, PlanStatus.executing)
            await session.commit()
        # Just claimed: alive, however old the plan is.
        assert await orchestrator.recover_stale_plans(get_engine(), plan.conversation_id) == 0

        await plan.age()
        assert await orchestrator.recover_stale_plans(get_engine(), plan.conversation_id) == 1
        status, steps, messages = await plan.state()
        assert status == PlanStatus.failed
        assert {s.status for s in steps} == {StepStatus.skipped}
        assert len(_results(messages)) == 3


async def test_a_step_longer_than_the_threshold_is_not_reaped(
    client: httpx.AsyncClient,
    scripted_llm: dict[str, Any],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(orchestrator, "HEARTBEAT_SECONDS", 0.2)
    tool = Tool(monkeypatch, hold_at=1)
    async with client:
        plan = await _waiting(client, scripted_llm)
        scripted_llm["queue"] = [text_turn("done")]
        task = asyncio.create_task(plan.approve())
        await asyncio.wait_for(tool.holding.wait(), 30)
        await plan.age()  # the step has been running for an hour
        async with asyncio.timeout(30):  # until the next heartbeat
            while await plan.silent_for() > timedelta(minutes=1):  # noqa: ASYNC110
                await asyncio.sleep(0.1)
        assert await orchestrator.recover_stale_plans(get_engine(), plan.conversation_id) == 0
        tool.release.set()
        await task
        status, _, _ = await plan.state()
        assert status == PlanStatus.completed


async def test_the_original_process_coming_back_writes_nothing(
    client: httpx.AsyncClient,
    scripted_llm: dict[str, Any],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(orchestrator, "HEARTBEAT_SECONDS", 3600)  # a stalled process
    tool = Tool(monkeypatch, hold_at=1)
    async with client:
        plan = await _waiting(client, scripted_llm)
        task = asyncio.create_task(plan.approve())
        await asyncio.wait_for(tool.holding.wait(), 30)
        await plan.age()
        assert await orchestrator.recover_stale_plans(get_engine(), plan.conversation_id) == 1
        status, steps, messages = await plan.state()
        before = (status, [(s.status, s.error, s.result_summary) for s in steps], len(messages))

        tool.release.set()
        with pytest.raises(ApiError) as refused:
            await task
        assert (refused.value.code, refused.value.status) == ("plan.interrupted", 409)
        status, steps, messages = await plan.state()
        after = (status, [(s.status, s.error, s.result_summary) for s in steps], len(messages))
        assert after == before
        assert tool.calls == ["a"]


async def test_opening_the_conversation_recovers_the_plan(
    client: httpx.AsyncClient,
    scripted_llm: dict[str, Any],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool = Tool(monkeypatch, hold_at=1)
    async with client:
        for path in ("conversations/{c}/messages", "conversations/{c}/plans", "plans/{p}"):
            tool.calls.clear()
            tool.holding.clear()
            plan = await _waiting(client, scripted_llm)
            await _die_during(plan, tool)
            await plan.age()
            url = "/api/v1/" + path.format(c=plan.conversation_id, p=plan.plan_id)
            r = await client.get(url, headers=plan.user["headers"])
            assert r.status_code == 200, r.text
            status, _, _ = await plan.state()
            assert status == PlanStatus.failed, path


async def test_the_scheduled_sweep_recovers_and_is_scheduled(
    client: httpx.AsyncClient,
    scripted_llm: dict[str, Any],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = scheduler.recover_stale_plans_task.name
    assert name in [e["task"] for e in celery_app.conf.beat_schedule.values()]
    assert "studio_api.agent.scheduler" in celery_app.conf.imports
    tool = Tool(monkeypatch, hold_at=1)
    async with client:
        plan = await _waiting(client, scripted_llm)
        await _die_during(plan, tool)
        await plan.age()
        await scheduler._recover()
        status, _, _ = await plan.state()
        assert status == PlanStatus.failed
