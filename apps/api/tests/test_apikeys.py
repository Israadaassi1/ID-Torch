"""Per-user, per-project API keys (FR-1.5). DB-backed — needs Postgres, same
as every integration test in this suite (collected here, run via CI/local
Postgres)."""

import httpx

from helpers import add_member, make_project, make_user


async def test_create_list_and_use_an_api_key(client: httpx.AsyncClient) -> None:
    async with client:
        owner = await make_user(client, "owner")
        pid = await make_project(client, owner)

        r = await client.post(
            f"/api/v1/projects/{pid}/api-keys",
            json={"name": "ci"},
            headers=owner["headers"],
        )
        assert r.status_code == 201, r.text
        created = r.json()
        assert created["key"].startswith("psa_")
        assert created["revoked_at"] is None

        # Listing never returns the plaintext or a hash.
        r = await client.get(f"/api/v1/projects/{pid}/api-keys", headers=owner["headers"])
        assert r.status_code == 200
        listed = r.json()
        assert len(listed) == 1
        assert listed[0]["name"] == "ci"
        assert "key" not in listed[0] or listed[0]["key"] is None

        # The key authenticates as its owner, scoped to this project.
        key_headers = {"authorization": f"Bearer {created['key']}"}
        r = await client.get(f"/api/v1/projects/{pid}", headers=key_headers)
        assert r.status_code == 200
        assert r.json()["role"] == "owner"

        # Using it updates last_used_at.
        r = await client.get(f"/api/v1/projects/{pid}/api-keys", headers=owner["headers"])
        assert r.json()[0]["last_used_at"] is not None


async def test_api_key_cannot_reach_a_different_project(client: httpx.AsyncClient) -> None:
    async with client:
        owner = await make_user(client, "owner")
        pid_a = await make_project(client, owner)
        pid_b = await make_project(client, owner)

        r = await client.post(
            f"/api/v1/projects/{pid_a}/api-keys",
            json={"name": "scoped"},
            headers=owner["headers"],
        )
        key_headers = {"authorization": f"Bearer {r.json()['key']}"}

        # The owner IS a member of project B too, but this key is scoped to A.
        r = await client.get(f"/api/v1/projects/{pid_b}", headers=key_headers)
        assert r.status_code == 404


async def test_revoked_key_is_rejected(client: httpx.AsyncClient) -> None:
    async with client:
        owner = await make_user(client, "owner")
        pid = await make_project(client, owner)

        r = await client.post(
            f"/api/v1/projects/{pid}/api-keys",
            json={"name": "to-revoke"},
            headers=owner["headers"],
        )
        created = r.json()
        key_headers = {"authorization": f"Bearer {created['key']}"}

        r = await client.post(
            f"/api/v1/projects/{pid}/api-keys/{created['id']}/revoke",
            headers=owner["headers"],
        )
        assert r.status_code == 200
        assert r.json()["revoked_at"] is not None

        r = await client.get(f"/api/v1/projects/{pid}", headers=key_headers)
        assert r.status_code == 401

        # Revoking twice is a conflict, not a silent no-op.
        r = await client.post(
            f"/api/v1/projects/{pid}/api-keys/{created['id']}/revoke",
            headers=owner["headers"],
        )
        assert r.status_code == 409


async def test_a_nonexistent_key_is_rejected(client: httpx.AsyncClient) -> None:
    async with client:
        owner = await make_user(client, "owner")
        pid = await make_project(client, owner)
        r = await client.get(
            f"/api/v1/projects/{pid}",
            headers={"authorization": "Bearer psa_not-a-real-key"},
        )
        assert r.status_code == 401


async def test_a_key_only_ever_grants_its_owners_own_role(client: httpx.AsyncClient) -> None:
    """A viewer's key must not act as anything more than a viewer, even
    though any member may self-service mint one (apikeys/service.py's
    design: it's never a separate identity with its own role)."""
    async with client:
        owner = await make_user(client, "owner")
        viewer = await make_user(client, "viewer")
        pid = await make_project(client, owner)
        await add_member(client, pid, owner, viewer, "viewer")

        r = await client.post(
            f"/api/v1/projects/{pid}/api-keys",
            json={"name": "viewer-key"},
            headers=viewer["headers"],
        )
        assert r.status_code == 201
        key_headers = {"authorization": f"Bearer {r.json()['key']}"}

        r = await client.get(f"/api/v1/projects/{pid}", headers=key_headers)
        assert r.status_code == 200 and r.json()["role"] == "viewer"

        # A viewer-role key can't do an admin-only action.
        r = await client.patch(
            f"/api/v1/projects/{pid}/settings",
            json={"auto_approve_agent": True},
            headers=key_headers,
        )
        assert r.status_code == 403
