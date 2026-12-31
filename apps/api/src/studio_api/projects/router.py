import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api import quotas
from studio_api.apikeys import service as apikeys_service
from studio_api.auth.deps import CurrentUser
from studio_api.db import get_session
from studio_api.errors import ApiError
from studio_api.models import Project, Role
from studio_api.projects import service
from studio_api.projects.deps import ProjectCtx, require_project_role
from studio_api.projects.schemas import (
    AcceptInvitationResponse,
    ApiKeyResponse,
    CreateApiKeyRequest,
    CreateInvitationRequest,
    CreateProjectRequest,
    DeleteProjectRequest,
    InvitationResponse,
    MemberResponse,
    ProjectResponse,
    ProjectSettings,
    SettingsHistoryEntry,
    UpdateMemberRequest,
    UpdateProjectRequest,
    UpdateProjectSettingsRequest,
    UsageSummaryResponse,
    settings_updates,
)
from studio_api.projects.scope import key_project

router = APIRouter(tags=["projects"])

Session = Annotated[AsyncSession, Depends(get_session)]

ViewerCtx = Annotated[ProjectCtx, Depends(require_project_role(Role.viewer))]
AdminCtx = Annotated[ProjectCtx, Depends(require_project_role(Role.admin))]
OwnerCtx = Annotated[ProjectCtx, Depends(require_project_role(Role.owner))]


def _project_response(project: Project, role: Role) -> ProjectResponse:
    return ProjectResponse(
        id=project.id,
        name=project.name,
        slug=project.slug,
        description=project.description,
        role=role,
        archived_at=project.archived_at,
        created_at=project.created_at,
        settings=ProjectSettings(**project.settings),
    )


@router.post("/projects", status_code=status.HTTP_201_CREATED)
async def create_project(
    body: CreateProjectRequest, user: CurrentUser, session: Session
) -> ProjectResponse:
    project = await service.create_project(session, user, body.name, body.description)
    return _project_response(project, Role.owner)


@router.get("/projects")
async def list_projects(user: CurrentUser, session: Session) -> list[ProjectResponse]:
    return [_project_response(p, r) for p, r in await service.list_projects(session, user.id)]


@router.get("/projects/{project_id}")
async def get_project(ctx: ViewerCtx) -> ProjectResponse:
    return _project_response(ctx.project, ctx.role)


@router.patch("/projects/{project_id}")
async def update_project(body: UpdateProjectRequest, ctx: AdminCtx) -> ProjectResponse:
    project = await service.update_project(
        ctx.session, ctx.project, body.name, body.description, body.archived, ctx.user_id
    )
    return _project_response(project, ctx.role)


@router.delete("/projects/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_project(body: DeleteProjectRequest, ctx: OwnerCtx) -> None:
    await service.soft_delete_project(ctx.session, ctx.project, body.confirm_name, ctx.user_id)


@router.patch("/projects/{project_id}/settings")
async def update_project_settings(
    body: UpdateProjectSettingsRequest, ctx: AdminCtx
) -> ProjectResponse:
    updates = settings_updates(body)
    # A leaked key must not remove an approval step for everyone in the project.
    drops_approval = (
        updates.get("auto_approve_agent") is True or updates.get("require_prod_approval") is False
    )
    if drops_approval and key_project(ctx.session) is not None:
        raise ApiError(
            "rbac.forbidden",
            "Removing an approval step requires signing in, not an API key.",
            403,
        )
    project = await service.update_project_settings(ctx.session, ctx.project, updates, ctx.user_id)
    return _project_response(project, ctx.role)


@router.get("/projects/{project_id}/usage")
async def get_usage(ctx: ViewerCtx) -> UsageSummaryResponse:
    """NFR-7: today's usage against each configured quota."""
    summary = await quotas.usage_summary(ctx.session, ctx.project.id)
    return UsageSummaryResponse.model_validate(summary)


@router.get("/projects/{project_id}/settings/history")
async def get_settings_history(ctx: AdminCtx) -> list[SettingsHistoryEntry]:
    rows = await service.settings_history(ctx.session, ctx.project.id)
    return [
        SettingsHistoryEntry(
            changed_at=log.created_at,
            changed_by=log.actor_id,
            changed_by_name=name,
            changes=log.payload,
        )
        for log, name in rows
    ]


# --- API keys (FR-1.5) -----------------------------------------------------
# Self-service: a key only ever grants what its own owner already has (see
# apikeys/service.py), so any member may mint/list/revoke their own keys —
# no admin gate needed, and a viewer only ever sees their own key metadata.


@router.post("/projects/{project_id}/api-keys", status_code=status.HTTP_201_CREATED)
async def create_api_key(body: CreateApiKeyRequest, ctx: ViewerCtx) -> ApiKeyResponse:
    key, plain = await apikeys_service.create_api_key(
        ctx.session, ctx.user_id, ctx.project.id, body.name
    )
    return ApiKeyResponse(
        id=key.id,
        name=key.name,
        created_at=key.created_at,
        last_used_at=None,
        revoked_at=None,
        key=plain,
    )


@router.get("/projects/{project_id}/api-keys")
async def list_api_keys(ctx: ViewerCtx) -> list[ApiKeyResponse]:
    keys = await apikeys_service.list_api_keys(ctx.session, ctx.user_id, ctx.project.id)
    return [
        ApiKeyResponse(
            id=k.id,
            name=k.name,
            created_at=k.created_at,
            last_used_at=k.last_used_at,
            revoked_at=k.revoked_at,
        )
        for k in keys
    ]


@router.post("/projects/{project_id}/api-keys/{key_id}/revoke")
async def revoke_api_key(key_id: uuid.UUID, ctx: ViewerCtx) -> ApiKeyResponse:
    key = await apikeys_service.revoke_api_key(ctx.session, ctx.user_id, ctx.project.id, key_id)
    return ApiKeyResponse(
        id=key.id,
        name=key.name,
        created_at=key.created_at,
        last_used_at=key.last_used_at,
        revoked_at=key.revoked_at,
    )


# --- Members -------------------------------------------------------------


@router.get("/projects/{project_id}/members")
async def list_members(ctx: ViewerCtx) -> list[MemberResponse]:
    rows = await service.list_members(ctx.session, ctx.project.id)
    return [
        MemberResponse(user_id=u.id, email=u.email, name=u.name, role=Role(m.role)) for m, u in rows
    ]


@router.patch("/projects/{project_id}/members/{user_id}")
async def change_member_role(
    user_id: uuid.UUID, body: UpdateMemberRequest, ctx: AdminCtx
) -> MemberResponse:
    member = await service.change_member_role(
        ctx.session, ctx.project, ctx.role, user_id, body.role, ctx.user_id
    )
    rows = await service.list_members(ctx.session, ctx.project.id)
    target = next((u for m, u in rows if u.id == user_id), None)
    assert target is not None
    return MemberResponse(
        user_id=user_id, email=target.email, name=target.name, role=Role(member.role)
    )


@router.delete("/projects/{project_id}/members/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_member(user_id: uuid.UUID, ctx: ViewerCtx) -> None:
    # Fine-grained rules (self-removal vs admin removal) live in the service.
    await service.remove_member(ctx.session, ctx.project, ctx.role, ctx.user_id, user_id)


# --- Invitations ----------------------------------------------------------


@router.post("/projects/{project_id}/members", status_code=status.HTTP_201_CREATED)
async def invite_member(body: CreateInvitationRequest, ctx: AdminCtx) -> InvitationResponse:
    invitation, token = await service.create_invitation(
        ctx.session, ctx.project, ctx.role, ctx.user_id, body.email, body.role
    )
    return InvitationResponse(
        id=invitation.id,
        email=invitation.email,
        role=Role(invitation.role),
        expires_at=invitation.expires_at,
        token=token,
    )


@router.post("/invitations/{token}/accept")
async def accept_invitation(
    token: str, user: CurrentUser, session: Session
) -> AcceptInvitationResponse:
    invitation = await service.accept_invitation(session, user, token)
    return AcceptInvitationResponse(project_id=invitation.project_id, role=Role(invitation.role))
