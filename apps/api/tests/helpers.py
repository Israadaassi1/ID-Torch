"""Shared test helpers: create users, projects, and memberships over HTTP."""

import uuid
from typing import Any

import httpx

PASSWORD = "s3cret-passw0rd!"


async def make_user(client: httpx.AsyncClient, label: str) -> dict[str, Any]:
    """Register + login; returns {email, id, headers}."""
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
