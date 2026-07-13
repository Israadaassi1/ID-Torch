import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.auth.deps import CurrentUser
from studio_api.db import get_session
from studio_api.models import Project, Role
from studio_api.projects import service
from studio_api.projects.deps import ProjectCtx, require_project_role
from studio_api.projects.schemas import (
    AcceptInvitationResponse,
    CreateInvitationRequest,
    CreateProjectRequest,
    DeleteProjectRequest,
    InvitationResponse,
    MemberResponse,
    ProjectResponse,
    UpdateMemberRequest,
    UpdateProjectRequest,
)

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


# --- Members -------------------------------------------------------------


@router.get("/projects/{project_id}/members")
async def list_members(ctx: ViewerCtx) -> list[MemberResponse]:
    rows = await service.list_members(ctx.session, ctx.project.id)
    return [
        MemberResponse(user_id=u.id, email=u.email, name=u.name, role=Role(m.role))
        for m, u in rows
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


@router.delete(
    "/projects/{project_id}/members/{user_id}", status_code=status.HTTP_204_NO_CONTENT
)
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
    return AcceptInvitationResponse(
        project_id=invitation.project_id, role=Role(invitation.role)
    )
