"""Project, membership, and invitation flows (FR-1.3, FR-1.4, FR-16.1)."""

import hashlib
import re
import secrets
import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.audit.service import audit
from studio_api.errors import ApiError
from studio_api.events.service import emit
from studio_api.models import ActorType, Invitation, Project, ProjectMember, Role, User
from studio_api.models.project import ROLE_ORDER

INVITE_PREFIX = "psi_"
INVITE_TTL_DAYS = 7


def _now() -> datetime:
    return datetime.now(UTC)


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "project"


async def _unique_slug(session: AsyncSession, owner_id: uuid.UUID, name: str) -> str:
    base = _slugify(name)[:120]
    slug = base
    while True:
        clash = await session.scalar(
            select(Project.id).where(Project.owner_id == owner_id, Project.slug == slug)
        )
        if clash is None:
            return slug
        slug = f"{base}-{secrets.token_hex(2)}"


async def create_project(
    session: AsyncSession, owner: User, name: str, description: str | None
) -> Project:
    project = Project(
        owner_id=owner.id,
        name=name.strip(),
        slug=await _unique_slug(session, owner.id, name),
        description=description,
        settings={},
    )
    session.add(project)
    await session.flush()
    session.add(ProjectMember(project_id=project.id, user_id=owner.id, role=Role.owner))
    await session.commit()
    await session.refresh(project)
    await emit(
        session,
        event="project.created",
        project_id=project.id,
        payload={"name": project.name},
        actor_type=ActorType.user,
        actor_id=owner.id,
    )
    return project


async def list_projects(session: AsyncSession, user_id: uuid.UUID) -> list[tuple[Project, Role]]:
    rows = await session.execute(
        select(Project, ProjectMember.role)
        .join(ProjectMember, ProjectMember.project_id == Project.id)
        .where(ProjectMember.user_id == user_id, Project.deleted_at.is_(None))
        .order_by(Project.created_at.desc())
    )
    return [(p, Role(r)) for p, r in rows.all()]


async def update_project(
    session: AsyncSession,
    project: Project,
    name: str | None,
    description: str | None,
    archived: bool | None,
    actor_id: uuid.UUID | None = None,
) -> Project:
    changes: dict[str, object] = {}
    if name is not None:
        project.name = name.strip()
        changes["name"] = project.name
    if description is not None:
        project.description = description
        changes["description"] = True
    if archived is not None:
        project.archived_at = _now() if archived else None
        changes["archived"] = archived
    session.add(project)
    await session.commit()
    await session.refresh(project)
    if changes:
        await emit(
            session,
            event="project.updated",
            project_id=project.id,
            payload=changes,
            actor_type=ActorType.user,
            actor_id=actor_id,
        )
    return project


async def soft_delete_project(
    session: AsyncSession,
    project: Project,
    confirm_name: str,
    actor_id: uuid.UUID | None = None,
) -> None:
    if confirm_name != project.name:
        raise ApiError(
            "validation.failed",
            "Type the exact project name to confirm deletion.",
            422,
            {"expected": project.name},
        )
    project.deleted_at = _now()
    session.add(project)
    await session.commit()
    await audit(
        session, "project.deleted", actor_id=actor_id,
        target=f"project:{project.id}", payload={"name": project.name},
    )


async def list_members(
    session: AsyncSession, project_id: uuid.UUID
) -> list[tuple[ProjectMember, User]]:
    rows = await session.execute(
        select(ProjectMember, User)
        .join(User, User.id == ProjectMember.user_id)
        .where(ProjectMember.project_id == project_id)
        .order_by(ProjectMember.created_at)
    )
    return list(rows.tuples().all())


def _assert_role_grantable(actor_role: Role, target_role: Role) -> None:
    if target_role == Role.owner:
        raise ApiError("rbac.forbidden", "The owner role cannot be granted.", 403)
    # Only the owner may grant or revoke admin.
    if target_role == Role.admin and actor_role != Role.owner:
        raise ApiError("rbac.forbidden", "Only the owner can manage admins.", 403)


async def change_member_role(
    session: AsyncSession,
    project: Project,
    actor_role: Role,
    target_user_id: uuid.UUID,
    new_role: Role,
    actor_id: uuid.UUID | None = None,
) -> ProjectMember:
    member = await session.get(ProjectMember, (project.id, target_user_id))
    if member is None:
        raise ApiError("resource.not_found", "Member not found.", 404)
    if member.role == Role.owner:
        raise ApiError("rbac.forbidden", "The owner's role cannot be changed.", 403)
    if member.role == Role.admin and actor_role != Role.owner:
        raise ApiError("rbac.forbidden", "Only the owner can manage admins.", 403)
    _assert_role_grantable(actor_role, new_role)
    previous_role = Role(member.role)
    member.role = new_role
    session.add(member)
    await session.commit()
    await audit(
        session, "project.member_role_changed", actor_id=actor_id,
        target=f"project:{project.id}",
        payload={
            "user_id": str(target_user_id),
            "from": previous_role.value,
            "to": new_role.value,
        },
    )
    return member


async def remove_member(
    session: AsyncSession,
    project: Project,
    actor_role: Role,
    actor_id: uuid.UUID,
    target_user_id: uuid.UUID,
) -> None:
    member = await session.get(ProjectMember, (project.id, target_user_id))
    if member is None:
        raise ApiError("resource.not_found", "Member not found.", 404)
    if member.role == Role.owner:
        raise ApiError("rbac.forbidden", "The owner cannot be removed.", 403)
    is_self = target_user_id == actor_id
    if not is_self:
        if ROLE_ORDER[actor_role] < ROLE_ORDER[Role.admin]:
            raise ApiError("rbac.forbidden", "Removing members requires admin.", 403)
        if member.role == Role.admin and actor_role != Role.owner:
            raise ApiError("rbac.forbidden", "Only the owner can remove admins.", 403)
    await session.delete(member)
    await session.commit()
    await audit(
        session, "project.member_removed", actor_id=actor_id,
        target=f"project:{project.id}",
        payload={"user_id": str(target_user_id), "self_removal": is_self},
    )


async def create_invitation(
    session: AsyncSession,
    project: Project,
    actor_role: Role,
    inviter_id: uuid.UUID,
    email: str,
    role: Role,
) -> tuple[Invitation, str]:
    _assert_role_grantable(actor_role, role)
    email = email.strip().lower()

    existing_user = await session.scalar(select(User).where(User.email == email))
    if existing_user is not None:
        already = await session.get(ProjectMember, (project.id, existing_user.id))
        if already is not None:
            raise ApiError("resource.conflict", "This user is already a member.", 409)

    plain = INVITE_PREFIX + secrets.token_urlsafe(32)
    invitation = Invitation(
        project_id=project.id,
        email=email,
        role=role,
        token_hash=hashlib.sha256(plain.encode()).hexdigest(),
        invited_by=inviter_id,
        expires_at=_now() + timedelta(days=INVITE_TTL_DAYS),
    )
    session.add(invitation)
    await session.commit()
    await session.refresh(invitation)
    return invitation, plain


async def accept_invitation(session: AsyncSession, user: User, token_plain: str) -> Invitation:
    token_hash = hashlib.sha256(token_plain.encode()).hexdigest()
    invitation = await session.scalar(
        select(Invitation).where(Invitation.token_hash == token_hash)
    )
    if invitation is None or invitation.accepted_at is not None:
        raise ApiError("resource.not_found", "Invitation not found.", 404)
    if invitation.expires_at <= _now():
        raise ApiError("auth.token_expired", "Invitation has expired.", 401)
    if invitation.email != user.email:
        raise ApiError(
            "rbac.forbidden", "This invitation was issued to a different email address.", 403
        )

    project = await session.get(Project, invitation.project_id)
    if project is None or project.deleted_at is not None:
        raise ApiError("resource.not_found", "Project not found.", 404)

    already = await session.get(ProjectMember, (invitation.project_id, user.id))
    if already is None:
        session.add(
            ProjectMember(
                project_id=invitation.project_id, user_id=user.id, role=invitation.role
            )
        )
    invitation.accepted_at = _now()
    session.add(invitation)
    await session.commit()
    await emit(
        session,
        event="member.added",
        project_id=invitation.project_id,
        payload={"user_id": str(user.id), "role": invitation.role.value},
        actor_type=ActorType.user,
        actor_id=user.id,
    )
    return invitation
