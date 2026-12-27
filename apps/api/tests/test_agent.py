"""Agent orchestration tests (FR-2.1–2.7) — recorded mode per
docs/09-testing-strategy.md §5: the LLM is a scripted queue of turns; the
tests verify the orchestration around it, especially the plan gate:
mutating tools NEVER execute without approval.
"""

import uuid
from typing import Any

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from helpers import add_member, make_project, make_user
from studio_api.agent import llm_client
from studio_api.agent.llm_client import AgentTurn, LlmUsage
from studio_api.agent.prompts import SYSTEM_PROMPT, system_prompt_for
from studio_api.models import MlModel, Plan, Project

USAGE = LlmUsage(
    model="claude-opus-4-8",
    input_tokens=100,
    output_tokens=50,
    cache_read_tokens=0,
    cache_write_tokens=0,
)


def text_turn(text: str) -> AgentTurn:
    return AgentTurn(
        content=[{"type": "text", "text": text}], stop_reason="end_turn", usage=USAGE
    )


def tool_turn(calls: list[tuple[str, dict[str, Any]]], text: str = "") -> AgentTurn:
    content: list[dict[str, Any]] = []
    if text:
        content.append({"type": "text", "text": text})
    for i, (name, args) in enumerate(calls):
        content.append(
            {"type": "tool_use", "id": f"toolu_{name}_{i}", "name": name, "input": args}
        )
    return AgentTurn(content=content, stop_reason="tool_use", usage=USAGE)


@pytest.fixture
def scripted_llm(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    state: dict[str, Any] = {"queue": [], "requests": []}

    async def fake_turn(
        system: str,
        tools: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        on_text: Any = None,
        **kwargs: Any,
    ) -> AgentTurn:
        state["requests"].append({"system": system, "tools": tools, "messages": messages})
        assert state["queue"], "scripted LLM queue exhausted"
        turn: AgentTurn = state["queue"].pop(0)
        if on_text is not None:
            for block in turn.content:
                if block.get("type") == "text" and block.get("text"):
                    await on_text(block["text"])
        return turn

    monkeypatch.setattr(llm_client, "is_configured", lambda: True)
    monkeypatch.setattr(llm_client, "stream_agent_turn", fake_turn)
    return state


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
