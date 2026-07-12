import uuid

import httpx


def unique_email() -> str:
    return f"user-{uuid.uuid4().hex[:10]}@example.com"


PASSWORD = "s3cret-passw0rd!"


async def register(
    client: httpx.AsyncClient, email: str, password: str = PASSWORD
) -> httpx.Response:
    return await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password, "name": "Test User"},
    )


async def login(
    client: httpx.AsyncClient, email: str, password: str = PASSWORD
) -> httpx.Response:
    return await client.post("/api/v1/auth/login", json={"email": email, "password": password})


async def test_register_login_me_flow(client: httpx.AsyncClient) -> None:
    email = unique_email()
    async with client:
        r = await register(client, email)
        assert r.status_code == 201, r.text
        assert r.json()["email"] == email

        r = await login(client, email)
        assert r.status_code == 200, r.text
        tokens = r.json()
        assert tokens["token_type"] == "bearer"
        assert tokens["expires_in"] == 900
        assert tokens["refresh_token"].startswith("psr_")

        r = await client.get(
            "/api/v1/me", headers={"authorization": f"Bearer {tokens['access_token']}"}
        )
        assert r.status_code == 200
        assert r.json()["email"] == email


async def test_email_is_normalized_and_duplicates_conflict(client: httpx.AsyncClient) -> None:
    email = unique_email()
    async with client:
        assert (await register(client, email)).status_code == 201
        r = await register(client, email.upper())
        assert r.status_code == 409
        assert r.json()["error"]["code"] == "resource.conflict"
        # Login with different casing still works.
        assert (await login(client, email.upper())).status_code == 200


async def test_login_wrong_password_is_401(client: httpx.AsyncClient) -> None:
    email = unique_email()
    async with client:
        await register(client, email)
        r = await login(client, email, password="wrong-password-123")
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "auth.invalid_credentials"


async def test_me_requires_valid_token(client: httpx.AsyncClient) -> None:
    async with client:
        r = await client.get("/api/v1/me")
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "auth.missing_token"

        r = await client.get("/api/v1/me", headers={"authorization": "Bearer garbage"})
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "auth.invalid_token"


async def test_refresh_rotation_and_reuse_detection(client: httpx.AsyncClient) -> None:
    email = unique_email()
    async with client:
        await register(client, email)
        first = (await login(client, email)).json()

        # Rotate: old refresh yields a new pair.
        r = await client.post(
            "/api/v1/auth/refresh", json={"refresh_token": first["refresh_token"]}
        )
        assert r.status_code == 200, r.text
        second = r.json()
        assert second["refresh_token"] != first["refresh_token"]

        # Reusing the ORIGINAL (now rotated) token is theft → family revoked.
        r = await client.post(
            "/api/v1/auth/refresh", json={"refresh_token": first["refresh_token"]}
        )
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "auth.refresh_reused"

        # The descendant token from the same family is dead too.
        r = await client.post(
            "/api/v1/auth/refresh", json={"refresh_token": second["refresh_token"]}
        )
        assert r.status_code == 401


async def test_logout_revokes_refresh(client: httpx.AsyncClient) -> None:
    email = unique_email()
    async with client:
        await register(client, email)
        tokens = (await login(client, email)).json()

        r = await client.post(
            "/api/v1/auth/logout", json={"refresh_token": tokens["refresh_token"]}
        )
        assert r.status_code == 204

        r = await client.post(
            "/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]}
        )
        assert r.status_code == 401


async def test_update_me(client: httpx.AsyncClient) -> None:
    email = unique_email()
    async with client:
        await register(client, email)
        tokens = (await login(client, email)).json()
        headers = {"authorization": f"Bearer {tokens['access_token']}"}

        r = await client.patch(
            "/api/v1/me", json={"name": "Renamed", "learning_mode_default": True}, headers=headers
        )
        assert r.status_code == 200
        body = r.json()
        assert body["name"] == "Renamed"
        assert body["learning_mode_default"] is True
