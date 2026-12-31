"""Agent orchestration tests (FR-2.1–2.7) — recorded mode per
docs/09-testing-strategy.md §5: the LLM is a scripted queue of turns; the
tests verify the orchestration around it, especially the plan gate:
mutating tools NEVER execute without approval.
"""

import asyncio
import copy
import itertools
import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from helpers import add_member, make_project, make_user
from studio_api.agent import llm_client, orchestrator
from studio_api.agent.history import request_history
from studio_api.agent.llm_client import AgentTurn, LlmUsage
from studio_api.agent.messages import add_message
from studio_api.agent.prompts import SYSTEM_PROMPT, system_prompt_for
from studio_api.agent.tools import get_tool
from studio_api.db import get_engine
from studio_api.errors import ApiError
from studio_api.models import (
    Conversation,
    Diagnosis,
    Message,
    MessageRole,
    MlModel,
    Plan,
    PlanStatus,
    Project,
    Run,
    VersionStatus,
)
from studio_api.training.debugger import post_diagnosis_message
from test_agent_tools import _dataset_version

USAGE = LlmUsage(
    model="claude-opus-4-8",
    input_tokens=100,
    output_tokens=50,
    cache_read_tokens=0,
    cache_write_tokens=0,
)


_ids = itertools.count()


def rule_violations(messages: list[dict[str, Any]]) -> list[str]:
    """The Messages API's rules for a request, written apart from the code under
    test and applied to every request the fake model receives."""
    if not messages:
        return ["empty request"]
    found = []
    if messages[0]["role"] != "user":
        found.append("does not start with a user message")
    if messages[-1]["role"] != "user":
        found.append("does not end with a user message")
    seen: set[str] = set()
    open_calls: set[str] = set()
    for i, message in enumerate(messages):
        content = message["content"]
        if not content:
            found.append(f"message {i} is empty")
        kinds = [b["type"] for b in content]
        results = [b["tool_use_id"] for b in content if b["type"] == "tool_result"]
        if results and message["role"] != "user":
            found.append(f"message {i}: tool_result outside a user message")
        if kinds[: len(results)] != ["tool_result"] * len(results):
            found.append(f"message {i}: tool_result blocks do not come first")
        if sorted(results) != sorted(open_calls):
            found.append(f"message {i}: results {results} for calls {sorted(open_calls)}")
        calls = [b["id"] for b in content if b["type"] == "tool_use"]
        if seen.intersection(calls) or len(set(calls)) != len(calls):
            found.append(f"message {i}: tool_use id used twice")
        seen.update(calls)
        open_calls = set(calls)
    if open_calls:
        found.append("tool_use without a result at the end")
    return found


def text_turn(text: str) -> AgentTurn:
    return AgentTurn(
        content=[{"type": "text", "text": text}], stop_reason="end_turn", usage=USAGE
    )


def tool_turn(calls: list[tuple[str, dict[str, Any]]], text: str = "") -> AgentTurn:
    content: list[dict[str, Any]] = []
    if text:
        content.append({"type": "text", "text": text})
    for name, args in calls:
        content.append(
            # Unique, as the API's ids are.
            {"type": "tool_use", "id": f"toolu_{name}_{next(_ids)}", "name": name, "input": args}
        )
    return AgentTurn(content=content, stop_reason="tool_use", usage=USAGE)


@pytest.fixture
def scripted_llm(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    state: dict[str, Any] = {"queue": [], "requests": [], "violations": []}

    async def fake_turn(
        system: str,
        tools: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        on_text: Any = None,
        **kwargs: Any,
    ) -> AgentTurn:
        state["requests"].append({"system": system, "tools": tools, "messages": messages})
        broken = rule_violations(messages)
        state["violations"] += broken
        assert not broken, broken
        assert state["queue"], "scripted LLM queue exhausted"
        turn: AgentTurn = state["queue"].pop(0)
        if on_text is not None:
            for block in turn.content:
                if block.get("type") == "text" and block.get("text"):
                    await on_text(block["text"])
        return turn

    monkeypatch.setattr(llm_client, "is_configured", lambda: True)
    monkeypatch.setattr(llm_client, "stream_agent_turn", fake_turn)
    yield state
    # Again here, in case something between swallowed the assertion above.
    assert state["violations"] == []


async def start_conversation(
    client: httpx.AsyncClient, headers: dict[str, str], pid: str
) -> str:
    r = await client.post(f"/api/v1/projects/{pid}/conversations", headers=headers)
    assert r.status_code == 201, r.text
    return str(r.json()["id"])


async def test_read_only_tools_execute_inline(
    client: httpx.AsyncClient, scripted_llm: dict[str, Any]
) -> None:
    scripted_llm["queue"] = [
        tool_turn([("list_datasets", {})], text="Let me check your datasets."),
        text_turn("You have no datasets yet — upload one in the Dataset Studio."),
    ]
    async with client:
        user = await make_user(client, "asker")
        pid = await make_project(client, user)
        conv = await start_conversation(client, user["headers"], pid)

        r = await client.post(
            f"/api/v1/conversations/{conv}/messages",
            json={"content": "what datasets do I have?"},
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        assert r.json()["status"] == "completed"
        assert r.json()["plan"] is None

        r = await client.get(
            f"/api/v1/conversations/{conv}/messages", headers=user["headers"]
        )
        messages = r.json()
        roles = [m["role"] for m in messages]
        # user → assistant(tool_use) → user(tool_result) → assistant(final)
        assert roles == ["user", "assistant", "user", "assistant"]
        assert messages[2]["content"][0]["type"] == "tool_result"
        assert "0 dataset(s)" in messages[2]["content"][0]["content"]

    # The second model request carried the tool result + project context.
    second = scripted_llm["requests"][1]["messages"]
    assert any(
        b.get("type") == "tool_result"
        for m in second
        for b in m["content"]
        if isinstance(b, dict)
    )
    assert "project_context" in str(second[-1]["content"])
    # R5.4: the digest now also carries deployment state, previously absent
    # entirely (present as "[]" here since this fresh project has none).
    assert '"deployments"' in str(second[-1]["content"])


async def test_mutating_tool_pauses_for_approval_then_executes(
    client: httpx.AsyncClient, db_session: AsyncSession, scripted_llm: dict[str, Any]
) -> None:
    scripted_llm["queue"] = [
        tool_turn(
            [
                (
                    "create_model",
                    {
                        "name": "agent-mlp",
                        "task": "tabular_classification",
                        "template": "tabular_mlp",
                        "template_params": {"num_features": 4, "num_outputs": 2},
                    },
                )
            ],
            text="I'll create a small MLP for this.",
        ),
        text_turn("Done — the model is ready to train."),
    ]
    async with client:
        user = await make_user(client, "planner")
        pid = await make_project(client, user)
        conv = await start_conversation(client, user["headers"], pid)

        r = await client.post(
            f"/api/v1/conversations/{conv}/messages",
            json={"content": "build me a model"},
            headers=user["headers"],
        )
        body = r.json()
        assert body["status"] == "awaiting_approval"
        plan = body["plan"]
        assert plan["steps"][0]["tool_name"] == "create_model"
        assert plan["steps"][0]["status"] == "pending"

        # THE GATE: nothing was created yet.
        models = list(
            (
                await db_session.scalars(
                    select(MlModel).where(MlModel.project_id == uuid.UUID(pid))
                )
            ).all()
        )
        assert models == []

        r = await client.post(
            f"/api/v1/plans/{plan['id']}/approve", json={}, headers=user["headers"]
        )
        assert r.status_code == 200, r.text
        assert r.json()["status"] == "completed"

        # Now it exists, and the step cites it (FR-2.6).
        r = await client.get(f"/api/v1/plans/{plan['id']}", headers=user["headers"])
        executed = r.json()
        assert executed["status"] == "completed"
        step = executed["steps"][0]
        assert step["status"] == "succeeded"
        assert "agent-mlp" in step["result_summary"]
        assert "model_id" in step["result_refs"]

    models = list(
        (
            await db_session.scalars(
                select(MlModel).where(MlModel.project_id == uuid.UUID(pid))
            )
        ).all()
    )
    assert len(models) == 1 and models[0].name == "agent-mlp"


async def test_reject_plan_never_executes(
    client: httpx.AsyncClient, db_session: AsyncSession, scripted_llm: dict[str, Any]
) -> None:
    scripted_llm["queue"] = [
        tool_turn(
            [
                (
                    "create_model",
                    {"name": "unwanted", "task": "tabular_classification",
                     "template": "tabular_mlp"},
                )
            ]
        ),
        text_turn("Understood — I won't create it."),
    ]
    async with client:
        user = await make_user(client, "rejector")
        pid = await make_project(client, user)
        conv = await start_conversation(client, user["headers"], pid)

        r = await client.post(
            f"/api/v1/conversations/{conv}/messages",
            json={"content": "make a model"},
            headers=user["headers"],
        )
        plan_id = r.json()["plan"]["id"]

        r = await client.post(f"/api/v1/plans/{plan_id}/reject", headers=user["headers"])
        assert r.json()["status"] == "completed"

        r = await client.get(f"/api/v1/plans/{plan_id}", headers=user["headers"])
        assert r.json()["status"] == "rejected"
        assert r.json()["steps"][0]["status"] == "rejected"

    models = list(
        (
            await db_session.scalars(
                select(MlModel).where(MlModel.project_id == uuid.UUID(pid))
            )
        ).all()
    )
    assert models == []


async def test_auto_approve_mode_executes_without_pausing(
    client: httpx.AsyncClient, db_session: AsyncSession, scripted_llm: dict[str, Any]
) -> None:
    scripted_llm["queue"] = [
        tool_turn(
            [
                (
                    "create_model",
                    {"name": "auto-mlp", "task": "tabular_classification",
                     "template": "tabular_mlp"},
                )
            ]
        ),
        text_turn("Created it directly (auto-approve is on)."),
    ]
    async with client:
        user = await make_user(client, "autouser")
        pid = await make_project(client, user)

        project = await db_session.get(Project, uuid.UUID(pid))
        assert project is not None
        project.settings = {"auto_approve_agent": True}
        db_session.add(project)
        await db_session.commit()

        conv = await start_conversation(client, user["headers"], pid)
        r = await client.post(
            f"/api/v1/conversations/{conv}/messages",
            json={"content": "make a model"},
            headers=user["headers"],
        )
        assert r.json()["status"] == "completed"

    # Executed AND audited: the plan exists, marked auto_approved.
    plans = list(
        (
            await db_session.scalars(
                select(Plan).where(Plan.project_id == uuid.UUID(pid))
            )
        ).all()
    )
    assert len(plans) == 1 and plans[0].auto_approved
    models = list(
        (
            await db_session.scalars(
                select(MlModel).where(MlModel.project_id == uuid.UUID(pid))
            )
        ).all()
    )
    assert len(models) == 1 and models[0].name == "auto-mlp"


async def test_step_edit_before_approval(
    client: httpx.AsyncClient, db_session: AsyncSession, scripted_llm: dict[str, Any]
) -> None:
    scripted_llm["queue"] = [
        tool_turn(
            [
                (
                    "create_model",
                    {"name": "draft-name", "task": "tabular_classification",
                     "template": "tabular_mlp"},
                )
            ]
        ),
        text_turn("Done."),
    ]
    async with client:
        user = await make_user(client, "editor")
        pid = await make_project(client, user)
        conv = await start_conversation(client, user["headers"], pid)
        r = await client.post(
            f"/api/v1/conversations/{conv}/messages",
            json={"content": "make a model"},
            headers=user["headers"],
        )
        plan = r.json()["plan"]
        step = plan["steps"][0]

        edited_args = dict(step["tool_args"], name="renamed-by-user")
        r = await client.patch(
            f"/api/v1/plans/{plan['id']}/steps/{step['id']}",
            json={"tool_args": edited_args},
            headers=user["headers"],
        )
        assert r.status_code == 200

        await client.post(
            f"/api/v1/plans/{plan['id']}/approve", json={}, headers=user["headers"]
        )

    models = list(
        (
            await db_session.scalars(
                select(MlModel).where(MlModel.project_id == uuid.UUID(pid))
            )
        ).all()
    )
    assert len(models) == 1 and models[0].name == "renamed-by-user"


async def test_viewer_cannot_chat_and_no_key_degrades(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        owner = await make_user(client, "owner")
        viewer = await make_user(client, "viewer")
        pid = await make_project(client, owner)
        await add_member(client, pid, owner, viewer, "viewer")
        conv = await start_conversation(client, owner["headers"], pid)

        r = await client.post(
            f"/api/v1/conversations/{conv}/messages",
            json={"content": "hi"},
            headers=viewer["headers"],
        )
        assert r.status_code == 403

        # No key configured (test default) → 503 with a stable code.
        r = await client.post(
            f"/api/v1/conversations/{conv}/messages",
            json={"content": "hi"},
            headers=owner["headers"],
        )
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "ai.not_configured"


async def test_learning_mode_selects_the_pedagogy_prompt_per_user(
    client: httpx.AsyncClient, scripted_llm: dict[str, Any]
) -> None:
    """FR-17.3: the saved learning_mode_default decides which system prompt the
    model gets, and toggling it applies from the next turn."""
    scripted_llm["queue"] = [text_turn("one"), text_turn("two"), text_turn("three")]
    async with client:
        user = await make_user(client, "learner")
        pid = await make_project(client, user)
        conv = await start_conversation(client, user["headers"], pid)

        async def ask(text: str) -> None:
            r = await client.post(
                f"/api/v1/conversations/{conv}/messages",
                json={"content": text},
                headers=user["headers"],
            )
            assert r.status_code == 200, r.text

        # Off by default: the plain prompt.
        await ask("hello")

        # On: the same conversation now gets the learning-mode prompt.
        r = await client.patch(
            "/api/v1/me", json={"learning_mode_default": True}, headers=user["headers"]
        )
        assert r.status_code == 200, r.text
        await ask("explain a conv layer")

        # Off again: back to the plain prompt.
        r = await client.patch(
            "/api/v1/me", json={"learning_mode_default": False}, headers=user["headers"]
        )
        assert r.status_code == 200, r.text
        await ask("thanks")

    systems = [req["system"] for req in scripted_llm["requests"]]
    assert systems == [SYSTEM_PROMPT, system_prompt_for(True), SYSTEM_PROMPT]


async def test_pending_plans_are_listed_from_the_server_for_every_member(
    client: httpx.AsyncClient, scripted_llm: dict[str, Any]
) -> None:
    """A plan awaiting approval must be findable after a reload, in another
    tab, and by a teammate — none of which sessionStorage could do."""
    create = (
        "create_model",
        {"name": "m", "task": "tabular_classification", "template": "tabular_mlp"},
    )
    # Propose, reject (the model replies), then propose again: the realistic
    # order — a conversation can't take a new message mid-tool-call.
    scripted_llm["queue"] = [
        tool_turn([create]), text_turn("Understood, not creating it."), tool_turn([create]),
    ]
    async with client:
        owner = await make_user(client, "planowner")
        teammate = await make_user(client, "planviewer")
        outsider = await make_user(client, "planoutsider")
        pid = await make_project(client, owner)
        await add_member(client, pid, owner, teammate, "viewer")
        conv = await start_conversation(client, owner["headers"], pid)

        async def propose() -> str:
            r = await client.post(
                f"/api/v1/conversations/{conv}/messages",
                json={"content": "make a model"},
                headers=owner["headers"],
            )
            assert r.json()["status"] == "awaiting_approval", r.text
            return str(r.json()["plan"]["id"])

        first = await propose()
        r = await client.post(f"/api/v1/plans/{first}/reject", headers=owner["headers"])
        assert r.status_code == 200, r.text
        second = await propose()

        url = f"/api/v1/conversations/{conv}/plans"
        r = await client.get(url, headers=owner["headers"])
        assert [p["id"] for p in r.json()] == [second, first]  # newest first

        r = await client.get(url, params={"status": "awaiting_approval"},
                             headers=teammate["headers"])
        assert r.status_code == 200, r.text
        pending = r.json()
        assert [p["id"] for p in pending] == [second]
        assert pending[0]["steps"][0]["tool_name"] == "create_model"

        r = await client.get(url, params={"status": "not_a_status"}, headers=owner["headers"])
        assert r.status_code == 422
        r = await client.get(url, headers=outsider["headers"])
        assert r.status_code == 404


# --- Tools that fail on the approve path --------------------------------------


async def _approve(
    client: httpx.AsyncClient,
    scripted_llm: dict[str, Any],
    calls: list[tuple[str, dict[str, Any]]],
) -> tuple[dict[str, Any], str, list[dict[str, Any]], list[str]]:
    """Propose, approve over HTTP, and return the executed plan, the project,
    the stored tool results and the names of the project's models."""
    scripted_llm["queue"] = [tool_turn(calls), text_turn("Noted.")]
    user = await make_user(client, "approver")
    pid = await make_project(client, user)
    conv = await start_conversation(client, user["headers"], pid)
    r = await client.post(
        f"/api/v1/conversations/{conv}/messages",
        json={"content": "go"},
        headers=user["headers"],
    )
    plan_id = r.json()["plan"]["id"]
    r = await client.post(f"/api/v1/plans/{plan_id}/approve", json={}, headers=user["headers"])
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "completed"
    plan = (await client.get(f"/api/v1/plans/{plan_id}", headers=user["headers"])).json()
    messages = (
        await client.get(f"/api/v1/conversations/{conv}/messages", headers=user["headers"])
    ).json()
    results = [b for m in messages for b in m["content"] if b["type"] == "tool_result"]
    models = await client.get(f"/api/v1/projects/{pid}/models", headers=user["headers"])
    return plan, pid, results, [m["name"] for m in models.json()]


@pytest.mark.parametrize("how", ["flush fails", "rolls back itself", "raises after a write"])
async def test_a_failing_tool_leaves_the_plan_finished_and_nothing_half_written(
    client: httpx.AsyncClient,
    scripted_llm: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    how: str,
) -> None:
    async def bad(
        session: AsyncSession, project_id: uuid.UUID, actor: uuid.UUID, args: dict[str, Any]
    ) -> dict[str, Any]:
        name = "x" * 200 if how == "flush fails" else "half-written"
        session.add(MlModel(project_id=project_id, name=name, task="tabular_classification"))
        await session.flush()
        if how == "rolls back itself":
            await session.rollback()
            return {"summary": "gave up\x00", "error": True}
        raise ApiError("validation.failed", "nope", 422)

    tool = get_tool("create_model")
    assert tool is not None
    monkeypatch.setattr(tool, "handler", bad)
    async with client:
        plan, _, results, models = await _approve(
            client, scripted_llm, [("create_model", {}), ("create_model", {})]
        )

    assert plan["status"] == "failed", plan
    assert [s["status"] for s in plan["steps"]] == ["failed", "skipped"]
    assert [r["is_error"] for r in results] == [True, True]
    assert models == []


@pytest.mark.parametrize(
    ("tool_name", "args", "field"),
    [
        ("create_model", {"name": "x" * 121}, "name"),
        ("create_model", {"name": "  "}, "name"),
        ("create_hpo_study", {"name": "x" * 121}, "name"),
        ("create_hpo_study", {"name": "s", "label_column": "x" * 121}, "label_column"),
        ("register_model", {"registry_model_name": "x" * 121}, "registry_model_name"),
        ("run_explanation", {"method": "x" * 49}, "method"),
        ("update_model_ir", {"ir": {"name": "x" * 191}}, "ir.name"),
        ("write_code", {"files": {"model.py": "class " + "x" * 191 + ": pass"}}, "class name"),
    ],
)
async def test_strings_too_long_for_their_column_are_refused_by_name(
    client: httpx.AsyncClient,
    scripted_llm: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tool_name: str,
    args: dict[str, Any],
    field: str,
) -> None:
    from studio_api.agent import tools

    # The length checks come after the ownership checks; skip to them.
    anything = SimpleNamespace(
        id=uuid.uuid4(), project_id=None, ml_model_id=None, registry_model_id=None
    )

    real = get_tool(tool_name)
    assert real is not None
    handler = real.handler

    async def owned(
        session: AsyncSession, project_id: uuid.UUID, actor: uuid.UUID, given: dict[str, Any]
    ) -> dict[str, Any]:
        anything.project_id = project_id

        async def get(*a: Any, **k: Any) -> Any:
            return anything

        async def dataset(*a: Any) -> Any:
            return SimpleNamespace(id=uuid.uuid4(), status=VersionStatus.ready), None

        monkeypatch.setattr(session, "get", get)
        monkeypatch.setattr(tools, "_project_dataset_version", dataset)
        return await handler(session, project_id, actor, given)

    monkeypatch.setattr(real, "handler", owned)
    ids = dict.fromkeys(
        ("dataset_version_id", "model_id", "run_id", "registry_version_id"), str(uuid.uuid4())
    )
    base = {"task": "tabular_classification", "template": "tabular_mlp"}
    async with client:
        plan, _, _, models = await _approve(
            client, scripted_llm, [(tool_name, {**ids, **base, **args})]
        )

    [step] = plan["steps"]
    assert step["status"] == "failed", step
    assert step["result_summary"] is None
    assert field in step["error"] and "Error:" not in step["error"], step["error"]
    assert models == []


async def test_a_run_name_built_from_a_long_model_name_fits(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user = await make_user(client, "long-namer")
        pid = await make_project(client, user)
        dsv = await _dataset_version(client, user, pid)
        r = await client.post(
            f"/api/v1/projects/{pid}/models",
            json={
                "name": "m" * 120,
                "task": "tabular_classification",
                "template": "tabular_mlp",
                "template_params": {"num_features": 2, "num_outputs": 2},
            },
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        tool = get_tool("create_training_run")
        assert tool is not None
        result = await tool.handler(
            db_session,
            uuid.UUID(pid),
            uuid.UUID(user["id"]),
            {"model_version_id": r.json()["id"], "dataset_version_id": dsv, "epochs": 1},
        )
        assert not result.get("error"), result


# --- Message order when the clock steps back ----------------------------------


def _kinds(messages: list[dict[str, Any]]) -> list[str]:
    """Each message as "role:block-type", ignoring the context and summary text
    the request adds around the stored blocks."""
    kinds = []
    for message in messages:
        types = [b["type"] for b in message["content"]]
        kind = next((t for t in types if t.startswith("tool_")), "text")
        kinds.append(f"{message['role']}:{kind}")
    return kinds


async def _stamp_ahead(session: AsyncSession, conversation_id: str) -> None:
    """The newest message now reads as written a second in the future, which is
    what the next one sees after the clock steps back."""
    newest = await session.scalar(
        select(Message.id)
        .where(Message.conversation_id == uuid.UUID(conversation_id))
        .order_by(Message.created_at.desc(), Message.id.desc())
        .limit(1)
    )
    await session.execute(
        update(Message)
        .where(Message.id == newest)
        .values(created_at=datetime.now(UTC) + timedelta(seconds=1))
    )
    await session.commit()


@pytest.mark.parametrize("answer", ["approve", "reject"])
async def test_a_tool_result_stays_behind_its_tool_use_when_the_clock_steps_back(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    scripted_llm: dict[str, Any],
    answer: str,
) -> None:
    scripted_llm["queue"] = [tool_turn([("create_model", {})]), text_turn("Noted.")]
    async with client:
        user = await make_user(client, "skewed")
        pid = await make_project(client, user)
        conv = await start_conversation(client, user["headers"], pid)
        url = f"/api/v1/conversations/{conv}/messages"
        r = await client.post(url, json={"content": "go"}, headers=user["headers"])
        plan_id = r.json()["plan"]["id"]
        await _stamp_ahead(db_session, conv)

        r = await client.post(
            f"/api/v1/plans/{plan_id}/{answer}", json={}, headers=user["headers"]
        )
        assert r.status_code == 200, r.text
        stored = (await client.get(url, headers=user["headers"])).json()

    expected = ["user:text", "assistant:tool_use", "user:tool_result"]
    assert _kinds(stored) == [*expected, "assistant:text"]
    assert _kinds(scripted_llm["requests"][1]["messages"]) == expected


async def test_two_writers_to_one_conversation_take_turns(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user = await make_user(client, "racers")
        pid = await make_project(client, user)
        conv = await start_conversation(client, user["headers"], pid)
    cid = uuid.UUID(conv)
    await add_message(db_session, cid, MessageRole.user, [])
    await db_session.commit()
    await _stamp_ahead(db_session, conv)  # so that only the lock keeps them apart

    maker = async_sessionmaker(get_engine(), expire_on_commit=False)
    async with maker() as first, maker() as second:
        one = await add_message(first, cid, MessageRole.user, [])
        waiting = asyncio.create_task(add_message(second, cid, MessageRole.user, []))
        done, _ = await asyncio.wait({waiting}, timeout=1)
        assert not done, "the second writer did not wait for the first to commit"
        await first.commit()
        two = await waiting
        await second.commit()
    assert two.created_at > one.created_at


async def test_compaction_cuts_by_the_order_messages_are_read_in(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        user = await make_user(client, "compacted")
        pid = await make_project(client, user)
        conv = await start_conversation(client, user["headers"], pid)
    conversation = await db_session.get(Conversation, uuid.UUID(conv))
    assert conversation is not None
    start = datetime.now(UTC)
    # Ids run backwards against the stored order, as after a clock step.
    for position, number in enumerate((5, 4, 3, 2)):
        db_session.add(
            Message(
                id=uuid.UUID(int=number),
                conversation_id=conversation.id,
                role=MessageRole.user if position % 2 == 0 else MessageRole.assistant,
                content=[{"type": "text", "text": f"m{position}"}],
                created_at=start + timedelta(seconds=position),
            )
        )
    conversation.compacted_through_id = uuid.UUID(int=4)  # the second message
    conversation.compacted_summary = "earlier"
    await db_session.commit()

    sent = await orchestrator._build_request_messages(db_session, conversation)

    texts = [b["text"] for m in sent for b in m["content"] if b["text"].startswith("m")]
    assert texts == ["m2", "m3"]


# --- The request history obeys the API's rules --------------------------------


def _text(role: str, text: str) -> dict[str, Any]:
    return {"role": role, "content": [{"type": "text", "text": text}]}


def _use(*ids: str) -> dict[str, Any]:
    content: list[dict[str, Any]] = [{"type": "thinking", "thinking": "hm", "signature": "s"}]
    content += [{"type": "tool_use", "id": i, "name": "x", "input": {}} for i in ids]
    return {"role": "assistant", "content": content}


def _results(*ids: str) -> dict[str, Any]:
    return {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": i, "content": i} for i in ids],
    }


def test_a_valid_history_comes_back_unchanged() -> None:
    results = _results("b", "a")  # any order among themselves
    results["content"].append({"type": "text", "text": "and then"})
    history = [_text("user", "hi"), _use("a", "b"), results, _text("assistant", "ok"),
               _text("user", "one"), _text("user", "two")]
    before = copy.deepcopy(history)
    assert request_history(history) == before
    assert history == before


@pytest.mark.parametrize(
    ("history", "summary"),
    [
        # typed, and answered, while a plan waited; approved afterwards
        ([_text("user", "go"), _use("a"), _text("user", "wait"), _text("assistant", "sure"),
          _results("a")], None),
        # stored in the wrong order
        ([_text("user", "go"), _results("a"), _use("a"), _text("assistant", "done")], None),
        # one result of two, and a second copy of it
        ([_text("user", "go"), _use("a", "b"), _results("a"), _results("a")], None),
        # the call was compacted away
        ([_results("a"), _text("assistant", "done"), _text("user", "next")], "earlier"),
        ([_results("a")], "earlier"),
        ([_text("assistant", "a run failed")], None),
    ],
)
def test_any_stored_history_becomes_a_valid_request(
    history: list[dict[str, Any]], summary: str | None
) -> None:
    before = copy.deepcopy(history)
    repaired = request_history(history, summary)
    assert rule_violations(repaired) == []
    assert history == before
    # No text is lost or reordered.
    said = [b["text"] for m in history for b in m["content"] if b["type"] == "text"]
    sent = [b["text"] for m in repaired for b in m["content"] if b["type"] == "text"]
    assert [t for t in sent if t in said] == said
    # Thinking stays at the head of its own assistant message.
    for message in history:
        if message["content"][0]["type"] == "thinking":
            assert message in repaired


def _create_model(name: str) -> AgentTurn:
    return tool_turn(
        [("create_model", {"name": name, "task": "tabular_classification",
                           "template": "tabular_mlp",
                           "template_params": {"num_features": 4, "num_outputs": 2}})]
    )


async def _waiting_plan(
    client: httpx.AsyncClient, scripted_llm: dict[str, Any], *later: AgentTurn
) -> tuple[dict[str, str], str, str, str]:
    """A conversation stopped at a plan: (headers, project, conversation, plan)."""
    scripted_llm["queue"] = [_create_model("waiting-mlp"), *later]
    user = await make_user(client, "waiter")
    pid = await make_project(client, user)
    conv = await start_conversation(client, user["headers"], pid)
    r = await client.post(
        f"/api/v1/conversations/{conv}/messages",
        json={"content": "build me a model"},
        headers=user["headers"],
    )
    assert r.json()["status"] == "awaiting_approval", r.text
    return user["headers"], pid, conv, str(r.json()["plan"]["id"])


def _result_blocks(request: dict[str, Any]) -> list[dict[str, Any]]:
    return [b for m in request["messages"] for b in m["content"] if b["type"] == "tool_result"]


def _said(request: dict[str, Any], text: str) -> bool:
    return any(b.get("text") == text for m in request["messages"] for b in m["content"])


async def _answer(
    client: httpx.AsyncClient, headers: dict[str, str], plan: str, answer: str
) -> None:
    body: dict[str, Any] | None = {} if answer == "approve" else None
    r = await client.post(f"/api/v1/plans/{plan}/{answer}", headers=headers, json=body)
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "completed", r.text


@pytest.mark.parametrize("answer", ["approve", "reject"])
async def test_the_user_types_while_a_plan_waits(
    client: httpx.AsyncClient, scripted_llm: dict[str, Any], answer: str
) -> None:
    async with client:
        headers, _, conv, plan = await _waiting_plan(
            client, scripted_llm, text_turn("Sure."), text_turn("Done."), text_turn("Yes.")
        )
        r = await client.post(
            f"/api/v1/conversations/{conv}/messages",
            json={"content": "what will it do?"},
            headers=headers,
        )
        assert r.status_code == 200, r.text
        [placeholder] = _result_blocks(scripted_llm["requests"][1])
        assert placeholder["is_error"] and "No result recorded" in placeholder["content"]

        await _answer(client, headers, plan, answer)
        [result] = _result_blocks(scripted_llm["requests"][2])
        assert "No result recorded" not in result["content"]
        assert result["is_error"] is (answer == "reject")
        assert _said(scripted_llm["requests"][2], "what will it do?")

        # The conversation carries on afterwards.
        r = await client.post(
            f"/api/v1/conversations/{conv}/messages",
            json={"content": "thanks"},
            headers=headers,
        )
        assert r.status_code == 200, r.text


async def test_a_diagnosis_arrives_while_a_plan_waits(
    client: httpx.AsyncClient, db_session: AsyncSession, scripted_llm: dict[str, Any]
) -> None:
    async with client:
        headers, pid, _, plan = await _waiting_plan(client, scripted_llm, text_turn("Done."))
        run = Run(project_id=uuid.UUID(pid), name="r1")
        diagnosis = Diagnosis(
            root_cause="bad label", explanation_md="No such column.", fixes=[]
        )
        await post_diagnosis_message(db_session, run, diagnosis)
        await _answer(client, headers, plan, "approve")
        assert "bad label" in str(scripted_llm["requests"][1]["messages"])


async def test_a_turn_that_died_after_its_tool_call(
    client: httpx.AsyncClient, db_session: AsyncSession, scripted_llm: dict[str, Any]
) -> None:
    scripted_llm["queue"] = [text_turn("Back again.")]
    async with client:
        user = await make_user(client, "survivor")
        pid = await make_project(client, user)
        conv = await start_conversation(client, user["headers"], pid)
        for role, content in (
            (MessageRole.user, _text("user", "list them")["content"]),
            (MessageRole.assistant, _use("toolu_lost")["content"][1:]),
        ):
            await add_message(db_session, uuid.UUID(conv), role, content)
            await db_session.commit()

        r = await client.post(
            f"/api/v1/conversations/{conv}/messages",
            json={"content": "hello?"},
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        [result] = _result_blocks(scripted_llm["requests"][0])
        assert result["tool_use_id"] == "toolu_lost" and result["is_error"]


@pytest.mark.parametrize("case", ["misordered", "compacted"])
async def test_an_existing_conversation_is_repaired_on_the_way_out(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    scripted_llm: dict[str, Any],
    case: str,
) -> None:
    scripted_llm["queue"] = [text_turn("Fine.")]
    async with client:
        user = await make_user(client, "veteran")
        pid = await make_project(client, user)
        conv = await start_conversation(client, user["headers"], pid)
        call = _use("toolu_old")["content"][1:]
        result = _results("toolu_old")["content"]
        start = datetime.now(UTC) - timedelta(hours=1)
        rows = [
            (MessageRole.user, _text("user", "go")["content"]),
            (MessageRole.assistant, call),
            (MessageRole.user, result),
        ]
        if case == "misordered":
            rows[1], rows[2] = rows[2], rows[1]
        messages = [
            Message(
                conversation_id=uuid.UUID(conv),
                role=role,
                content=content,
                created_at=start + timedelta(seconds=n),
            )
            for n, (role, content) in enumerate(rows)
        ]
        db_session.add_all(messages)
        await db_session.commit()
        if case == "compacted":
            conversation = await db_session.get(Conversation, uuid.UUID(conv))
            assert conversation is not None
            conversation.compacted_summary = "They asked me to go."
            conversation.compacted_through_id = messages[1].id  # the tool_use
            await db_session.commit()

        r = await client.post(
            f"/api/v1/conversations/{conv}/messages",
            json={"content": "and now?"},
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
        sent = _result_blocks(scripted_llm["requests"][0])
        # A cutoff that had parted the call from its result is read from the call.
        assert [b["content"] for b in sent] == ["toolu_old"]


@pytest.mark.parametrize("second", ["approve", "reject"])
async def test_only_one_of_two_answers_to_a_plan_counts(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    scripted_llm: dict[str, Any],
    second: str,
) -> None:
    async with client:
        headers, pid, _, plan_id = await _waiting_plan(client, scripted_llm, text_turn("Done."))
    sessions = async_sessionmaker(get_engine(), expire_on_commit=False)
    async with sessions() as one, sessions() as two:
        # Both have read the plan while it was still waiting.
        first = await one.get(Plan, uuid.UUID(plan_id))
        stale = await two.get(Plan, uuid.UUID(plan_id))
        assert first is not None and stale is not None
        user_id = await one.scalar(
            select(Project.owner_id).where(Project.id == uuid.UUID(pid))
        )
        assert user_id is not None
        await orchestrator.approve_plan(one, first, user_id, None)
        with pytest.raises(ApiError) as refused:
            if second == "approve":
                await orchestrator.approve_plan(two, stale, user_id, None)
            else:
                await orchestrator.reject_plan(two, stale, user_id)
        assert (refused.value.code, refused.value.status) == ("plan.not_approved", 409)

    models = await db_session.scalars(
        select(MlModel).where(MlModel.project_id == uuid.UUID(pid))
    )
    assert len(models.all()) == 1
    plan = await db_session.get(Plan, uuid.UUID(plan_id))
    assert plan is not None and plan.status == PlanStatus.completed


async def test_an_auto_approved_plan_cannot_be_approved_while_it_runs(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    scripted_llm: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[PlanStatus] = []
    execute = orchestrator._execute_plan_steps

    async def watch(session: AsyncSession, plan: Plan, *args: Any, **kwargs: Any) -> None:
        seen.append(plan.status)
        await execute(session, plan, *args, **kwargs)

    monkeypatch.setattr(orchestrator, "_execute_plan_steps", watch)
    scripted_llm["queue"] = [_create_model("auto-mlp"), text_turn("Done.")]
    async with client:
        user = await make_user(client, "auto-runner")
        pid = await make_project(client, user)
        project = await db_session.get(Project, uuid.UUID(pid))
        assert project is not None
        project.settings = {"auto_approve_agent": True}
        await db_session.commit()
        conv = await start_conversation(client, user["headers"], pid)
        r = await client.post(
            f"/api/v1/conversations/{conv}/messages",
            json={"content": "build me a model"},
            headers=user["headers"],
        )
        assert r.status_code == 200, r.text
    assert seen == [PlanStatus.executing]  # never open to a second caller


async def test_an_edit_cannot_change_a_plan_that_is_being_approved(
    client: httpx.AsyncClient, scripted_llm: dict[str, Any]
) -> None:
    async with client:
        headers, _, _, plan_id = await _waiting_plan(client, scripted_llm)
        step = (await client.get(f"/api/v1/plans/{plan_id}", headers=headers)).json()["steps"][0]
        url = f"/api/v1/plans/{plan_id}/steps/{step['id']}"
        async with async_sessionmaker(get_engine())() as approver:
            # The claim is made but not committed: others still read "awaiting".
            await approver.execute(
                update(Plan)
                .where(Plan.id == uuid.UUID(plan_id))
                .values(status=PlanStatus.executing)
            )
            edit = asyncio.create_task(
                client.patch(url, json={"tool_args": {"name": "swapped"}}, headers=headers)
            )
            done, _ = await asyncio.wait({edit}, timeout=1)
            await approver.commit()
            r = await edit
        assert not done, "the edit did not wait for the claim"
        assert r.status_code == 409, r.text
        assert r.json()["error"]["code"] == "plan.not_approved"
        after = (await client.get(f"/api/v1/plans/{plan_id}", headers=headers)).json()
        assert after["steps"][0]["tool_args"] == step["tool_args"]


async def test_approval_runs_the_steps_as_edited(
    client: httpx.AsyncClient, db_session: AsyncSession, scripted_llm: dict[str, Any]
) -> None:
    async with client:
        headers, pid, _, plan_id = await _waiting_plan(client, scripted_llm, text_turn("Done."))
        async with async_sessionmaker(get_engine(), expire_on_commit=False)() as approver:
            plan = await approver.get(Plan, uuid.UUID(plan_id))
            assert plan is not None
            [step] = await orchestrator.plan_steps(approver, plan.id)  # read before the edit
            r = await client.patch(
                f"/api/v1/plans/{plan_id}/steps/{step.id}",
                json={"tool_args": {**step.tool_args, "name": "edited-mlp"}},
                headers=headers,
            )
            assert r.status_code == 200, r.text
            user_id = await approver.scalar(
                select(Project.owner_id).where(Project.id == uuid.UUID(pid))
            )
            assert user_id is not None
            await orchestrator.approve_plan(approver, plan, user_id, None)
    names = await db_session.scalars(
        select(MlModel.name).where(MlModel.project_id == uuid.UUID(pid))
    )
    assert names.all() == ["edited-mlp"]
