"""Projects + RBAC tests (FR-1.3, FR-1.4, FR-16.1).

Executes the permission matrix with real users against real Postgres:
outsiders see 404 (existence never leaks), under-privileged members see 403.
"""

import uuid
from typing import Any

import httpx

PASSWORD = "s3cret-passw0rd!"


async def make_user(client: httpx.AsyncClient, label: str) -> dict[str, Any]:
    """Register + login; returns {email, headers}."""
    email = f"{label}-{uuid.uuid4().hex[:10]}@example.com"
    r = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": PASSWORD, "name": label.title()},
    )
    assert r.status_code == 201, r.text
    user_id = r.json()["id"]
    r = await client.post("/api/v1/auth/login", json={"email": email, "password": PASSWORD})
    token = r.json()["access_token"]
    return {"email": email, "id": user_id, "headers": {"authorization": f"Bearer {token}"}}


async def make_project(
    client: httpx.AsyncClient, owner: dict[str, Any], name: str = "Brain MRI"
) -> str:
    r = await client.post("/api/v1/projects", json={"name": name}, headers=owner["headers"])
    assert r.status_code == 201, r.text
    return str(r.json()["id"])


async def add_member(
    client: httpx.AsyncClient,
    project_id: str,
    inviter: dict[str, Any],
    invitee: dict[str, Any],
    role: str,
) -> None:
    r = await client.post(
        f"/api/v1/projects/{project_id}/members",
        json={"email": invitee["email"], "role": role},
        headers=inviter["headers"],
    )
    assert r.status_code == 201, r.text
    token = r.json()["token"]
    r = await client.post(f"/api/v1/invitations/{token}/accept", headers=invitee["headers"])
    assert r.status_code == 200, r.text


async def test_create_and_list_projects(client: httpx.AsyncClient) -> None:
    async with client:
        alice = await make_user(client, "alice")
        bob = await make_user(client, "bob")
        pid = await make_project(client, alice)

        r = await client.get("/api/v1/projects", headers=alice["headers"])
        assert [p["id"] for p in r.json()] == [pid]
        assert r.json()[0]["role"] == "owner"
        assert r.json()[0]["slug"] == "brain-mri"

        # Bob sees nothing — and gets 404 (not 403) on direct access.
        r = await client.get("/api/v1/projects", headers=bob["headers"])
        assert r.json() == []
        r = await client.get(f"/api/v1/projects/{pid}", headers=bob["headers"])
        assert r.status_code == 404


async def test_invitation_flow_and_rbac_matrix(client: httpx.AsyncClient) -> None:
    async with client:
        owner = await make_user(client, "owner")
        editor = await make_user(client, "editor")
        viewer = await make_user(client, "viewer")
        pid = await make_project(client, owner)

        await add_member(client, pid, owner, editor, "editor")
        await add_member(client, pid, owner, viewer, "viewer")

        r = await client.get(f"/api/v1/projects/{pid}/members", headers=owner["headers"])
        assert {m["role"] for m in r.json()} == {"owner", "editor", "viewer"}

        # Viewer can read.
        r = await client.get(f"/api/v1/projects/{pid}", headers=viewer["headers"])
        assert r.status_code == 200 and r.json()["role"] == "viewer"

        # Viewer and editor cannot rename (admin+): 403 rbac.forbidden.
        for who in (viewer, editor):
            r = await client.patch(
                f"/api/v1/projects/{pid}", json={"name": "X"}, headers=who["headers"]
            )
            assert r.status_code == 403
            assert r.json()["error"]["code"] == "rbac.forbidden"

        # Editor cannot invite (admin+).
        r = await client.post(
            f"/api/v1/projects/{pid}/members",
            json={"email": "new@example.com", "role": "viewer"},
            headers=editor["headers"],
        )
        assert r.status_code == 403


async def test_invitation_wrong_email_rejected(client: httpx.AsyncClient) -> None:
    async with client:
        owner = await make_user(client, "owner")
        mallory = await make_user(client, "mallory")
        pid = await make_project(client, owner)

        r = await client.post(
            f"/api/v1/projects/{pid}/members",
            json={"email": "intended@example.com", "role": "editor"},
            headers=owner["headers"],
        )
        token = r.json()["token"]
        # Mallory holds the token but is not the intended recipient.
        r = await client.post(
            f"/api/v1/invitations/{token}/accept", headers=mallory["headers"]
        )
        assert r.status_code == 403


async def test_admin_management_rules(client: httpx.AsyncClient) -> None:
    async with client:
        owner = await make_user(client, "owner")
        admin = await make_user(client, "admin")
        editor = await make_user(client, "editor")
        pid = await make_project(client, owner)
        await add_member(client, pid, owner, admin, "admin")
        await add_member(client, pid, owner, editor, "editor")

        # Admin can demote an editor to viewer.
        r = await client.patch(
            f"/api/v1/projects/{pid}/members/{editor['id']}",
            json={"role": "viewer"},
            headers=admin["headers"],
        )
        assert r.status_code == 200 and r.json()["role"] == "viewer"

        # Admin cannot promote to admin — owner only.
        r = await client.patch(
            f"/api/v1/projects/{pid}/members/{editor['id']}",
            json={"role": "admin"},
            headers=admin["headers"],
        )
        assert r.status_code == 403

        # Nobody can grant owner.
        r = await client.patch(
            f"/api/v1/projects/{pid}/members/{editor['id']}",
            json={"role": "owner"},
            headers=owner["headers"],
        )
        assert r.status_code == 403

        # Owner cannot be removed.
        r = await client.request(
            "DELETE",
            f"/api/v1/projects/{pid}/members/{owner['id']}",
            headers=admin["headers"],
        )
        assert r.status_code == 403

        # A member can leave on their own.
        r = await client.request(
            "DELETE",
            f"/api/v1/projects/{pid}/members/{editor['id']}",
            headers=editor["headers"],
        )
        assert r.status_code == 204


async def test_delete_requires_typed_confirmation(client: httpx.AsyncClient) -> None:
    async with client:
        owner = await make_user(client, "owner")
        pid = await make_project(client, owner, name="Precious")

        r = await client.request(
            "DELETE",
            f"/api/v1/projects/{pid}",
            json={"confirm_name": "wrong"},
            headers=owner["headers"],
        )
        assert r.status_code == 422

        r = await client.request(
            "DELETE",
            f"/api/v1/projects/{pid}",
            json={"confirm_name": "Precious"},
            headers=owner["headers"],
        )
        assert r.status_code == 204

        # Soft-deleted → gone from list and direct access.
        r = await client.get("/api/v1/projects", headers=owner["headers"])
        assert r.json() == []
        r = await client.get(f"/api/v1/projects/{pid}", headers=owner["headers"])
        assert r.status_code == 404


async def test_archive_toggle(client: httpx.AsyncClient) -> None:
    async with client:
        owner = await make_user(client, "owner")
        pid = await make_project(client, owner)

        r = await client.patch(
            f"/api/v1/projects/{pid}", json={"archived": True}, headers=owner["headers"]
        )
        assert r.status_code == 200 and r.json()["archived_at"] is not None

        r = await client.patch(
            f"/api/v1/projects/{pid}", json={"archived": False}, headers=owner["headers"]
        )
        assert r.json()["archived_at"] is None
