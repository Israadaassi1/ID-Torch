"""Explainability endpoints (FR-11)."""

import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.auth.deps import CurrentUser
from studio_api.db import get_session
from studio_api.errors import ApiError
from studio_api.jobs import service as jobs_service
from studio_api.models import (
    Explanation,
    ExplanationStatus,
    ProjectMember,
    RegistryModel,
    RegistryVersion,
    Role,
)
from studio_api.models.project import ROLE_ORDER

router = APIRouter(tags=["explainability"])

Session = Annotated[AsyncSession, Depends(get_session)]


class ExplanationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    registry_version_id: uuid.UUID
    method: str
    status: ExplanationStatus
    result: dict[str, Any] | None
    error: str | None
    created_at: datetime


async def _version_project(
    session: AsyncSession, version_id: uuid.UUID, user_id: uuid.UUID, min_role: Role
) -> tuple[RegistryVersion, uuid.UUID]:
    version = await session.get(RegistryVersion, version_id)
    if version is None:
        raise ApiError("resource.not_found", "Registry version not found.", 404)
    model = await session.get(RegistryModel, version.registry_model_id)
    if model is None:
        raise ApiError("resource.not_found", "Registry version not found.", 404)
    member = await session.get(ProjectMember, (model.project_id, user_id))
    if member is None:
        raise ApiError("resource.not_found", "Registry version not found.", 404)
    if ROLE_ORDER[Role(member.role)] < ROLE_ORDER[min_role]:
        raise ApiError(
            "rbac.forbidden", f"This action requires the '{min_role.value}' role or higher.", 403
        )
    return version, model.project_id


@router.post(
    "/registry-versions/{version_id}/explain", status_code=status.HTTP_201_CREATED
)
async def create_explanation(
    version_id: uuid.UUID, user: CurrentUser, session: Session
) -> ExplanationResponse:
    version, project_id = await _version_project(session, version_id, user.id, Role.editor)
    explanation = Explanation(
        registry_version_id=version.id, method="permutation_importance"
    )
    session.add(explanation)
    await session.commit()
    await session.refresh(explanation)
    job = await jobs_service.enqueue_job(
        session,
        "analysis.explain",
        {"explanation_id": str(explanation.id)},
        project_id=project_id,
        created_by=user.id,
    )
    explanation.job_id = job.id
    session.add(explanation)
    await session.commit()
    await session.refresh(explanation)
    return ExplanationResponse.model_validate(explanation)


@router.get("/registry-versions/{version_id}/explanations")
async def list_explanations(
    version_id: uuid.UUID, user: CurrentUser, session: Session
) -> list[ExplanationResponse]:
    await _version_project(session, version_id, user.id, Role.viewer)
    rows = await session.scalars(
        select(Explanation)
        .where(Explanation.registry_version_id == version_id)
        .order_by(Explanation.created_at.desc())
    )
    return [ExplanationResponse.model_validate(e) for e in rows.all()]
