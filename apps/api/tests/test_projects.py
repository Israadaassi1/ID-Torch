"""Projects + RBAC tests (FR-1.3, FR-1.4, FR-16.1).

Executes the permission matrix with real users against real Postgres:
outsiders see 404 (existence never leaks), under-privileged members see 403.
"""

import uuid
from datetime import UTC, datetime, timedelta

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from helpers import add_member, make_project, make_user
from studio_api.models import Project
from studio_api.projects.schemas import (
    ProjectSettings,
    UpdateProjectSettingsRequest,
    settings_updates,
)
from studio_api.projects.service import purge_deleted_projects

# --- R5.2: settings_updates (pure, no DB) ------------------------------------


class TestSettingsUpdates:
    def test_an_empty_request_changes_nothing(self) -> None:
        assert settings_updates(UpdateProjectSettingsRequest()) == {}

    def test_only_the_field_the_client_actually_sent_is_included(self) -> None:
        assert settings_updates(UpdateProjectSettingsRequest(auto_approve_agent=True)) == {
            "auto_approve_agent": True
        }

    def test_both_fields_can_be_set_at_once(self) -> None:
        body = UpdateProjectSettingsRequest(auto_approve_agent=True, require_prod_approval=False)
        assert settings_updates(body) == {
            "auto_approve_agent": True,
            "require_prod_approval": False,
        }

    def test_an_explicit_null_is_dropped_like_an_absent_field(self) -> None:
        # Constructed via model_validate rather than the constructor so an
        # explicit `None` is recorded as "set" (unlike simply omitting the
        # field), exercising exclude_unset's actual distinction.
        body = UpdateProjectSettingsRequest.model_validate({"auto_approve_agent": None})
        assert settings_updates(body) == {}


class TestProjectSettingsDefaults:
    def test_defaults_to_both_toggles_off(self) -> None:
        settings = ProjectSettings()
        assert settings.auto_approve_agent is False
        assert settings.require_prod_approval is False

    def test_builds_from_the_stored_settings_dict(self) -> None:
        settings = ProjectSettings(**{"auto_approve_agent": True})
        assert settings.auto_approve_agent is True
        assert settings.require_prod_approval is False

    def test_ignores_unrelated_keys_in_the_stored_dict(self) -> None:
        # The JSONB column may one day carry other, unrelated keys.
        settings = ProjectSettings.model_validate({"some_future_key": "x"})
        assert settings.auto_approve_agent is False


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
        r = await client.post(f"/api/v1/invitations/{token}/accept", headers=mallory["headers"])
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


async def test_purge_removes_only_projects_past_the_grace_period(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    """R7.3: soft_delete_project only ever sets deleted_at — this proves the
    scheduled purge actually removes a project once 30 days have passed,
    and leaves a freshly-deleted one and a live one alone."""
    async with client:
        owner = await make_user(client, "purge-owner")
        old_pid = await make_project(client, owner, name="Old")
        fresh_pid = await make_project(client, owner, name="Fresh")
        live_pid = await make_project(client, owner, name="Live")

        for pid, name in [(old_pid, "Old"), (fresh_pid, "Fresh")]:
            r = await client.request(
                "DELETE", f"/api/v1/projects/{pid}", json={"confirm_name": name},
                headers=owner["headers"],
            )
            assert r.status_code == 204

    old_project = await db_session.get(Project, uuid.UUID(old_pid))
    assert old_project is not None
    old_project.deleted_at = datetime.now(UTC) - timedelta(days=31)
    db_session.add(old_project)
    await db_session.commit()

    purged = await purge_deleted_projects(db_session)
    assert purged == [uuid.UUID(old_pid)]

    assert await db_session.get(Project, uuid.UUID(old_pid)) is None
    assert (await db_session.get(Project, uuid.UUID(fresh_pid))) is not None
    assert (await db_session.get(Project, uuid.UUID(live_pid))) is not None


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


async def test_settings_default_off_and_are_readable_and_writable(
    client: httpx.AsyncClient,
) -> None:
    """R5.2: the write path agent/orchestrator.py's auto-approve gate and
    registry/router.py's production-approval gate were missing — both read
    `project.settings` directly from the DB, with no endpoint to set it."""
    async with client:
        owner = await make_user(client, "owner")
        pid = await make_project(client, owner)

        r = await client.get(f"/api/v1/projects/{pid}", headers=owner["headers"])
        no_quotas = {  # NFR-7: unset means unlimited
            "quota_ai_tokens_per_day": None,
            "quota_storage_bytes": None,
            "quota_training_minutes_per_day": None,
        }
        assert r.json()["settings"] == {
            **no_quotas,
            "auto_approve_agent": False,
            "require_prod_approval": False,
        }

        r = await client.patch(
            f"/api/v1/projects/{pid}/settings",
            json={"auto_approve_agent": True},
            headers=owner["headers"],
        )
        assert r.status_code == 200
        assert r.json()["settings"] == {
            **no_quotas,
            "auto_approve_agent": True,
            "require_prod_approval": False,
        }

        # A partial update leaves the other toggle exactly as it was.
        r = await client.patch(
            f"/api/v1/projects/{pid}/settings",
            json={"require_prod_approval": True},
            headers=owner["headers"],
        )
        assert r.json()["settings"] == {
            **no_quotas,
            "auto_approve_agent": True,
            "require_prod_approval": True,
        }


async def test_settings_history_records_changes_newest_first(client: httpx.AsyncClient) -> None:
    """FR-16.3: settings changes were already audited (R1.6); this is the
    missing read path to surface them as a history, same gap pattern as
    R5.2's missing settings write path."""
    async with client:
        owner = await make_user(client, "owner")
        pid = await make_project(client, owner)

        # Nothing changed yet.
        r = await client.get(f"/api/v1/projects/{pid}/settings/history", headers=owner["headers"])
        assert r.status_code == 200 and r.json() == []

        await client.patch(
            f"/api/v1/projects/{pid}/settings",
            json={"auto_approve_agent": True},
            headers=owner["headers"],
        )
        await client.patch(
            f"/api/v1/projects/{pid}/settings",
            json={"require_prod_approval": True},
            headers=owner["headers"],
        )

        r = await client.get(f"/api/v1/projects/{pid}/settings/history", headers=owner["headers"])
        assert r.status_code == 200
        history = r.json()
        assert len(history) == 2
        # Newest first.
        assert history[0]["changes"] == {"require_prod_approval": True}
        assert history[1]["changes"] == {"auto_approve_agent": True}
        assert history[0]["changed_by_name"] == "Owner"


async def test_settings_history_requires_admin(client: httpx.AsyncClient) -> None:
    async with client:
        owner = await make_user(client, "owner")
        viewer = await make_user(client, "viewer")
        pid = await make_project(client, owner)
        await add_member(client, pid, owner, viewer, "viewer")

        r = await client.get(
            f"/api/v1/projects/{pid}/settings/history", headers=viewer["headers"]
        )
        assert r.status_code == 403
        assert r.json()["error"]["code"] == "rbac.forbidden"


async def test_settings_require_admin(client: httpx.AsyncClient) -> None:
    async with client:
        owner = await make_user(client, "owner")
        editor = await make_user(client, "editor")
        pid = await make_project(client, owner)
        await add_member(client, pid, owner, editor, "editor")

        r = await client.patch(
            f"/api/v1/projects/{pid}/settings",
            json={"auto_approve_agent": True},
            headers=editor["headers"],
        )
        assert r.status_code == 403
        assert r.json()["error"]["code"] == "rbac.forbidden"
