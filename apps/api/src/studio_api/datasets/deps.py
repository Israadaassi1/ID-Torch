"""Dataset access control: resolve dataset → project membership → role check."""

import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.auth.deps import CurrentUser
from studio_api.db import get_session
from studio_api.errors import ApiError
from studio_api.models import Dataset, Project, ProjectMember, Role
from studio_api.models.project import ROLE_ORDER


@dataclass
class DatasetCtx:
    dataset: Dataset
    role: Role
    user_id: uuid.UUID
    session: AsyncSession


async def resolve_dataset(
    session: AsyncSession,
    dataset_id: uuid.UUID,
    user_id: uuid.UUID,
    min_role: Role,
    not_found: str = "Dataset not found.",
) -> tuple[Dataset, Role]:
    """`not_found` names what the caller asked for, so that an outsider can't
    tell a child of another project's dataset from an id that doesn't exist."""
    row = (
        await session.execute(
            select(Dataset, ProjectMember.role)
            .join(Project, Project.id == Dataset.project_id)
            .join(
                ProjectMember,
                (ProjectMember.project_id == Project.id) & (ProjectMember.user_id == user_id),
                isouter=True,
            )
            .where(
                Dataset.id == dataset_id,
                Dataset.deleted_at.is_(None),
                Project.deleted_at.is_(None),
            )
        )
    ).first()
    if row is None or row[1] is None:
        raise ApiError("resource.not_found", not_found, 404)
    dataset, role = row[0], Role(row[1])
    if ROLE_ORDER[role] < ROLE_ORDER[min_role]:
        raise ApiError(
            "rbac.forbidden", f"This action requires the '{min_role.value}' role or higher.", 403
        )
    return dataset, role


def require_dataset_role(min_role: Role) -> Callable[..., Awaitable[DatasetCtx]]:
    async def dependency(
        dataset_id: uuid.UUID,
        user: CurrentUser,
        session: Annotated[AsyncSession, Depends(get_session)],
    ) -> DatasetCtx:
        dataset, role = await resolve_dataset(session, dataset_id, user.id, min_role)
        return DatasetCtx(dataset=dataset, role=role, user_id=user.id, session=session)

    return dependency
