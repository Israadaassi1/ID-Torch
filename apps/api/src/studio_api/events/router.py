import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select

from studio_api.models import ActivityEvent, ActorType, Role
from studio_api.projects.deps import ProjectCtx, require_project_role

router = APIRouter(tags=["activity"])

ViewerCtx = Annotated[ProjectCtx, Depends(require_project_role(Role.viewer))]


class ActivityItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    actor_type: ActorType
    actor_id: uuid.UUID | None
    event: str
    payload: dict[str, Any]
    created_at: datetime


class ActivityPage(BaseModel):
    items: list[ActivityItem]
    next_cursor: str | None


@router.get("/projects/{project_id}/activity")
async def project_activity(
    ctx: ViewerCtx,
    cursor: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> ActivityPage:
    # UUIDv7 ids are time-ordered → the id itself is the keyset cursor.
    stmt = (
        select(ActivityEvent)
        .where(ActivityEvent.project_id == ctx.project.id)
        .order_by(ActivityEvent.id.desc())
        .limit(limit + 1)
    )
    if cursor:
        stmt = stmt.where(ActivityEvent.id < uuid.UUID(cursor))
    rows = list((await ctx.session.scalars(stmt)).all())

    next_cursor = str(rows[limit - 1].id) if len(rows) > limit else None
    return ActivityPage(
        items=[ActivityItem.model_validate(r) for r in rows[:limit]],
        next_cursor=next_cursor,
    )
