import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.auth.deps import CurrentUser
from studio_api.db import get_session
from studio_api.errors import ApiError
from studio_api.jobs import service
from studio_api.models import Job, JobStatus, ProjectMember, Role
from studio_api.models.project import ROLE_ORDER
from studio_api.projects.scope import key_project

router = APIRouter(tags=["jobs"])

Session = Annotated[AsyncSession, Depends(get_session)]


class JobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    project_id: uuid.UUID | None
    kind: str
    queue: str
    status: JobStatus
    args: dict[str, Any]
    progress: float
    error: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


async def _member_role(
    session: AsyncSession, project_id: uuid.UUID, user_id: uuid.UUID
) -> Role | None:
    member = await session.get(ProjectMember, (project_id, user_id))
    return Role(member.role) if member else None


async def _authorize(
    session: AsyncSession, job: Job, user_id: uuid.UUID, min_role: Role
) -> None:
    """A project's job needs current membership at min_role; a job with no
    project belongs to its creator (signed in, not through a project key).

    Members below min_role get 403; non-members get 404 so the job's
    existence never leaks outside the project.
    """
    if job.project_id is None:
        if job.created_by == user_id and key_project(session) is None:
            return
    else:
        role = await _member_role(session, job.project_id, user_id)
        if role is not None:
            if ROLE_ORDER[role] >= ROLE_ORDER[min_role]:
                return
            raise ApiError(
                "rbac.forbidden",
                f"This action requires the '{min_role.value}' role or higher.",
                403,
            )
    raise ApiError("resource.not_found", "Job not found.", 404)


@router.get("/jobs/{job_id}")
async def get_job(job_id: uuid.UUID, user: CurrentUser, session: Session) -> JobResponse:
    job = await service.get_job(session, job_id)
    await _authorize(session, job, user.id, Role.viewer)
    return JobResponse.model_validate(job)


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: uuid.UUID, user: CurrentUser, session: Session) -> JobResponse:
    job = await service.get_job(session, job_id)
    await _authorize(session, job, user.id, Role.editor)
    job = await service.cancel_job(session, job)
    return JobResponse.model_validate(job)
