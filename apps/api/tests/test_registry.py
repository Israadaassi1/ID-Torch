"""Registry tests (FR-12): registration, immutability, single-production
stage invariant + rollback, approval gate, checkpoint download."""

import uuid
from typing import Any

import httpx

from helpers import add_member, make_project, make_user
from test_datasets import create_dataset, upload_and_complete


async def _succeeded_run(client: httpx.AsyncClient, user: dict[str, Any], pid: str) -> str:
    """Train a run to completion so it can be registered."""
    dataset = await create_dataset(client, user["headers"], pid, "ds")
    csv = b"f1,f2,label\n0,0,a\n1,1,b\n3,3,a\n4,4,b\n0.1,0.1,a\n3.9,3.9,b\n"
    r = await upload_and_complete(client, user["headers"], dataset["id"], "d.csv", csv)
    dsv = r.json()["id"]
    r = await client.post(
        f"/api/v1/projects/{pid}/models",
        json={
            "name": "mlp",
            "task": "tabular_classification",
            "template": "tabular_mlp",
            "template_params": {"num_features": 2, "num_outputs": 2},
        },
        headers=user["headers"],
    )
    mv = r.json()["id"]
    r = await client.post(
        f"/api/v1/projects/{pid}/runs",
        json={"model_version_id": mv, "dataset_version_id": dsv, "config": {"epochs": 2}},
        headers=user["headers"],
    )
    run_id = r.json()["id"]
    assert r.json()["status"] == "succeeded", r.text  # eager training already ran
    return run_id


async def test_register_and_stage_lifecycle(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "registrar")
        pid = await make_project(client, user)
        run_id = await _succeeded_run(client, user, pid)

        r = await client.post(
            f"/api/v1/projects/{pid}/registry",
            json={"name": "iris-classifier"},
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        model_id = r.json()["id"]

        # Register two versions from the same run.
        v1 = (
            await client.post(
                f"/api/v1/registry/{model_id}/versions",
                json={"run_id": run_id},
                headers=user["headers"],
            )
        ).json()
        v2 = (
            await client.post(
                f"/api/v1/registry/{model_id}/versions",
                json={"run_id": run_id},
                headers=user["headers"],
            )
        ).json()
        assert v1["version"] == 1 and v2["version"] == 2
        assert v1["stage"] == "none"
        assert v1["signature"]["total_params"] > 0  # captured from shape report

        # Promote v1 to production.
        r = await client.post(
            f"/api/v1/registry-versions/{v1['id']}/stage",
            json={"stage": "production"},
            headers=user["headers"],
        )
        assert r.status_code == 200 and r.json()["stage"] == "production"

        # Promote v2 → v1 is auto-demoted (single-production invariant).
        await client.post(
            f"/api/v1/registry-versions/{v2['id']}/stage",
            json={"stage": "production"},
            headers=user["headers"],
        )
        r = await client.get(f"/api/v1/registry-versions/{v1['id']}", headers=user["headers"])
        assert r.json()["stage"] == "none"
        r = await client.get(f"/api/v1/registry-versions/{v2['id']}", headers=user["headers"])
        assert r.json()["stage"] == "production"

        # Rollback = promote v1 again.
        await client.post(
            f"/api/v1/registry-versions/{v1['id']}/stage",
            json={"stage": "production"},
            headers=user["headers"],
        )
        r = await client.get(f"/api/v1/registry-versions/{v2['id']}", headers=user["headers"])
        assert r.json()["stage"] == "none"

        # Checkpoint download redirects to presigned storage.
        r = await client.get(
            f"/api/v1/registry-versions/{v1['id']}/download", headers=user["headers"]
        )
        assert r.status_code == 307
        assert "model_v1.pt" in r.headers["location"]


async def test_only_succeeded_runs_registerable(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "reg2")
        pid = await make_project(client, user)
        await _succeeded_run(client, user, pid)
        model_id = (
            await client.post(
                f"/api/v1/projects/{pid}/registry",
                json={"name": "m"},
                headers=user["headers"],
            )
        ).json()["id"]

        # A fabricated random run id → 404.
        r = await client.post(
            f"/api/v1/registry/{model_id}/versions",
            json={"run_id": str(uuid.uuid4())},
            headers=user["headers"],
        )
        assert r.status_code == 404

        # Duplicate registry model name → conflict.
        r = await client.post(
            f"/api/v1/projects/{pid}/registry",
            json={"name": "m"},
            headers=user["headers"],
        )
        assert r.status_code == 409


async def test_production_approval_gate(client: httpx.AsyncClient, db_session: Any) -> None:
    async with client:
        owner = await make_user(client, "owner")
        editor = await make_user(client, "editor")
        pid = await make_project(client, owner)
        await add_member(client, pid, owner, editor, "editor")

        # Turn on the per-project approval requirement.
        from studio_api.models import Project

        project = await db_session.get(Project, uuid.UUID(pid))
        project.settings = {"require_prod_approval": True}
        db_session.add(project)
        await db_session.commit()

        run_id = await _succeeded_run(client, owner, pid)
        model_id = (
            await client.post(
                f"/api/v1/projects/{pid}/registry",
                json={"name": "gated"},
                headers=owner["headers"],
            )
        ).json()["id"]
        version = (
            await client.post(
                f"/api/v1/registry/{model_id}/versions",
                json={"run_id": run_id},
                headers=owner["headers"],
            )
        ).json()

        # Editor can stage to staging, but not to production.
        r = await client.post(
            f"/api/v1/registry-versions/{version['id']}/stage",
            json={"stage": "staging"},
            headers=editor["headers"],
        )
        assert r.status_code == 200
        r = await client.post(
            f"/api/v1/registry-versions/{version['id']}/stage",
            json={"stage": "production"},
            headers=editor["headers"],
        )
        assert r.status_code == 403

        # Owner (admin+) can.
        r = await client.post(
            f"/api/v1/registry-versions/{version['id']}/stage",
            json={"stage": "production"},
            headers=owner["headers"],
        )
        assert r.status_code == 200


async def test_promotion_request_and_reject_flow(
    client: httpx.AsyncClient, db_session: Any
) -> None:
    """R7.5: the editor-facing half of the same gate — ask, don't just get
    blocked. Rejecting is admin-only; any stage change (including a later
    approval, which is just an admin promoting directly) clears the request."""
    async with client:
        owner = await make_user(client, "owner")
        editor = await make_user(client, "editor")
        pid = await make_project(client, owner)
        await add_member(client, pid, owner, editor, "editor")

        from studio_api.models import Project

        project = await db_session.get(Project, uuid.UUID(pid))
        project.settings = {"require_prod_approval": True}
        db_session.add(project)
        await db_session.commit()

        run_id = await _succeeded_run(client, owner, pid)
        model_id = (
            await client.post(
                f"/api/v1/projects/{pid}/registry",
                json={"name": "gated2"},
                headers=owner["headers"],
            )
        ).json()["id"]
        version = (
            await client.post(
                f"/api/v1/registry/{model_id}/versions",
                json={"run_id": run_id},
                headers=owner["headers"],
            )
        ).json()

        # Editor can request; the response reflects the pending request.
        r = await client.post(
            f"/api/v1/registry-versions/{version['id']}/request-promotion",
            headers=editor["headers"],
        )
        assert r.status_code == 200, r.text
        assert r.json()["promotion_requested_by"] == editor["id"]
        assert r.json()["promotion_requested_at"] is not None

        # An alert landed for admins to see.
        r = await client.get(f"/api/v1/projects/{pid}/alerts", headers=owner["headers"])
        assert any("promotion requested" in a["title"] for a in r.json())

        # Editor cannot reject (admin+ only).
        r = await client.post(
            f"/api/v1/registry-versions/{version['id']}/reject-promotion",
            headers=editor["headers"],
        )
        assert r.status_code == 403

        # Owner rejects — the request clears.
        r = await client.post(
            f"/api/v1/registry-versions/{version['id']}/reject-promotion",
            headers=owner["headers"],
        )
        assert r.status_code == 200
        assert r.json()["promotion_requested_by"] is None

        # Rejecting again with nothing pending is a conflict.
        r = await client.post(
            f"/api/v1/registry-versions/{version['id']}/reject-promotion",
            headers=owner["headers"],
        )
        assert r.status_code == 409

        # Editor requests again; this time the owner approves by promoting
        # directly — that also clears the request as a side effect.
        await client.post(
            f"/api/v1/registry-versions/{version['id']}/request-promotion",
            headers=editor["headers"],
        )
        r = await client.post(
            f"/api/v1/registry-versions/{version['id']}/stage",
            json={"stage": "production"},
            headers=owner["headers"],
        )
        assert r.status_code == 200
        assert r.json()["stage"] == "production"
        assert r.json()["promotion_requested_by"] is None
