"""Project RBAC enforcement (FR-1.3, docs/08-security.md §2).

Usage:
    ctx: ProjectCtx = Depends(require_project_role(Role.editor))

Rules:
- project missing / soft-deleted / caller not a member → 404 resource.not_found
  (membership is never leaked to outsiders)
- member with insufficient role → 403 rbac.forbidden
"""

import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.auth.deps import CurrentUser
from studio_api.db import get_session
from studio_api.errors import ApiError
from studio_api.models import Project, ProjectMember, Role
from studio_api.models.project import ROLE_ORDER


@dataclass
class ProjectCtx:
    project: Project
    role: Role
    user_id: uuid.UUID
    session: AsyncSession


def require_project_role(
    min_role: Role,
) -> Callable[..., Awaitable[ProjectCtx]]:
    async def dependency(
        project_id: uuid.UUID,
        user: CurrentUser,
        session: Annotated[AsyncSession, Depends(get_session)],
        request: Request,
    ) -> ProjectCtx:
        # FR-1.5: a project-scoped API key must not reach any OTHER
        # project — 404, not 403, matching this function's own existence
        # leak rule below for a project the caller isn't a member of.
        scoped_project_id = getattr(request.state, "api_key_project_id", None)
        if scoped_project_id is not None and scoped_project_id != project_id:
            raise ApiError("resource.not_found", "Project not found.", 404)

        row = (
            await session.execute(
                select(Project, ProjectMember.role)
                .join(
                    ProjectMember,
                    (ProjectMember.project_id == Project.id)
                    & (ProjectMember.user_id == user.id),
                    isouter=True,
                )
                .where(Project.id == project_id, Project.deleted_at.is_(None))
            )
        ).first()

        if row is None or row[1] is None:
            raise ApiError("resource.not_found", "Project not found.", 404)

        project, role = row[0], Role(row[1])
        if ROLE_ORDER[role] < ROLE_ORDER[min_role]:
            raise ApiError(
                "rbac.forbidden",
                f"This action requires the '{min_role.value}' role or higher.",
                403,
            )
        return ProjectCtx(project=project, role=role, user_id=user.id, session=session)

    return dependency
