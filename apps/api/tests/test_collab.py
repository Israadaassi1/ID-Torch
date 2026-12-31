"""Collaboration tests (FR-16.2, FR-16.5): threaded comments, resolve, RBAC, AI summary."""

import uuid
from typing import Any

import httpx
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from helpers import add_member, make_project, make_user
from studio_api.agent import llm_client
from studio_api.agent.llm_client import LlmUsage
from studio_api.models import Comment, CommentTarget, MlModel, ModelVersion, Run

USAGE = LlmUsage(
    model="claude-opus-4-8", input_tokens=80, output_tokens=30,
    cache_read_tokens=0, cache_write_tokens=0,
)


async def _code_version(session: AsyncSession, pid: str) -> str:
    model = MlModel(project_id=uuid.UUID(pid), name="m")
    session.add(model)
    await session.flush()
    version = ModelVersion(ml_model_id=model.id, version=1, code_snapshot_key="x/y.json")
    session.add(version)
    await session.commit()
    return str(version.id)


async def _run_row(session: AsyncSession, pid: str) -> str:
    """A comment's target has to be a real run of the project."""
    model = MlModel(project_id=uuid.UUID(pid), name="m")
    session.add(model)
    await session.flush()
    version = ModelVersion(ml_model_id=model.id, version=1, code_snapshot_key="x/y.json")
    session.add(version)
    await session.flush()
    run = Run(
        project_id=model.project_id,
        ml_model_id=model.id,
        model_version_id=version.id,
        name="r",
    )
    session.add(run)
    await session.commit()
    return str(run.id)


async def _post_comment(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    pid: str,
    target_id: str,
    body: str,
    parent_id: str | None = None,
) -> httpx.Response:
    payload: dict[str, Any] = {
        "target_type": "run",
        "target_id": target_id,
        "body_md": body,
    }
    if parent_id is not None:
        payload["parent_id"] = parent_id
    return await client.post(
        f"/api/v1/projects/{pid}/comments", json=payload, headers=headers
    )


async def test_threaded_comments_and_resolve(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        owner = await make_user(client, "owner")
        pid = await make_project(client, owner)
        target = await _run_row(db_session, pid)

        r = await _post_comment(client, owner["headers"], pid, target, "Why did loss spike?")
        assert r.status_code == 201, r.text
        root = r.json()
        assert root["author_name"] == "Owner"
        assert root["resolved_at"] is None

        r = await _post_comment(
            client, owner["headers"], pid, target, "Bad LR.", parent_id=root["id"]
        )
        assert r.status_code == 201, r.text
        assert r.json()["parent_id"] == root["id"]

        # A comment on a different target must not appear when filtering.
        other = await _run_row(db_session, pid)
        r = await _post_comment(client, owner["headers"], pid, other, "elsewhere")
        assert r.status_code == 201, r.text

        r = await client.get(
            f"/api/v1/projects/{pid}/comments",
            params={"target_type": "run", "target_id": target},
            headers=owner["headers"],
        )
        assert r.status_code == 200
        thread = r.json()
        assert [c["body_md"] for c in thread] == ["Why did loss spike?", "Bad LR."]

        r = await client.post(
            f"/api/v1/comments/{root['id']}/resolve", headers=owner["headers"]
        )
        assert r.status_code == 200
        assert r.json()["resolved_at"] is not None


async def test_comment_rbac(client: httpx.AsyncClient, db_session: AsyncSession) -> None:
    async with client:
        owner = await make_user(client, "owner")
        viewer = await make_user(client, "viewer")
        outsider = await make_user(client, "outsider")
        pid = await make_project(client, owner)
        await add_member(client, pid, owner, viewer, "viewer")
        target = await _run_row(db_session, pid)

        # Outsider cannot even see existence.
        r = await _post_comment(client, outsider["headers"], pid, target, "hi")
        assert r.status_code == 404

        # Viewer can read but not write (needs editor).
        r = await _post_comment(client, viewer["headers"], pid, target, "hi")
        assert r.status_code == 403

        r = await _post_comment(client, owner["headers"], pid, target, "seeded")
        assert r.status_code == 201
        r = await client.get(
            f"/api/v1/projects/{pid}/comments", headers=viewer["headers"]
        )
        assert r.status_code == 200
        assert len(r.json()) == 1

        # Viewer cannot resolve (existence hidden vs forbidden: they are a member → 403).
        cid = r.json()[0]["id"]
        r = await client.post(
            f"/api/v1/comments/{cid}/resolve", headers=viewer["headers"]
        )
        assert r.status_code == 403
        # Outsider resolving a real comment gets 404 (no existence leak).
        r = await client.post(
            f"/api/v1/comments/{cid}/resolve", headers=outsider["headers"]
        )
        assert r.status_code == 404


async def test_summarize_thread_stubbed(
    client: httpx.AsyncClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studio_api.collab.router import ThreadSummaryResponse  # noqa: F401

    async def fake_generate(
        schema: type[Any], system: str, user_content: str, **kw: Any
    ) -> tuple[Any, LlmUsage]:
        assert "Why did loss spike" in user_content
        return (
            schema(
                summary_md="The team traced a loss spike to a high learning rate.",
                action_items=["Lower LR to 1e-4", "Re-run the training"],
            ),
            USAGE,
        )

    monkeypatch.setattr(llm_client, "is_configured", lambda: True)
    monkeypatch.setattr(llm_client, "generate_structured", fake_generate)

    async with client:
        owner = await make_user(client, "owner")
        pid = await make_project(client, owner)
        target = await _run_row(db_session, pid)
        await _post_comment(client, owner["headers"], pid, target, "Why did loss spike?")
        await _post_comment(client, owner["headers"], pid, target, "High LR, I think.")

        r = await client.post(
            f"/api/v1/projects/{pid}/comments/summarize",
            params={"target_type": "run", "target_id": target},
            headers=owner["headers"],
        )
        assert r.status_code == 200, r.text
        data = r.json()
        assert "loss spike" in data["summary_md"]
        assert len(data["action_items"]) == 2


async def test_summarize_thread_degrades_without_key(
    client: httpx.AsyncClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llm_client, "is_configured", lambda: False)
    async with client:
        owner = await make_user(client, "owner")
        pid = await make_project(client, owner)
        target = await _run_row(db_session, pid)
        await _post_comment(client, owner["headers"], pid, target, "single note")

        r = await client.post(
            f"/api/v1/projects/{pid}/comments/summarize",
            params={"target_type": "run", "target_id": target},
            headers=owner["headers"],
        )
        assert r.status_code == 503


async def test_a_code_file_target_must_be_a_model_version_of_the_project(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        owner = await make_user(client, "owner")
        other = await make_user(client, "other")
        pid = await make_project(client, owner)
        theirs = await make_project(client, other)
        own_version = await _code_version(db_session, pid)
        foreign = await _code_version(db_session, theirs)

        async def post(target_id: str) -> httpx.Response:
            return await client.post(
                f"/api/v1/projects/{pid}/comments",
                json={"target_type": "code_file", "target_id": target_id, "body_md": "x"},
                headers=owner["headers"],
            )

        assert (await post(own_version)).status_code == 201
        refused, missing = await post(foreign), await post(str(uuid.uuid4()))
        assert refused.status_code == missing.status_code == 404
        for key in ("code", "message"):
            assert refused.json()["error"][key] == missing.json()["error"][key]


async def test_an_old_code_file_comment_on_an_unknown_target_still_reads_and_resolves(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        owner = await make_user(client, "owner")
        pid = await make_project(client, owner)
        target = uuid.uuid4()
        old = Comment(
            project_id=uuid.UUID(pid),
            target_type=CommentTarget.code_file,
            target_id=target,
            body_md="from before the check",
        )
        db_session.add(old)
        await db_session.commit()
        r = await client.get(
            f"/api/v1/projects/{pid}/comments",
            params={"target_type": "code_file", "target_id": str(target)},
            headers=owner["headers"],
        )
        assert [c["body_md"] for c in r.json()] == ["from before the check"]
        r = await client.post(f"/api/v1/comments/{old.id}/resolve", headers=owner["headers"])
        assert r.status_code == 200
