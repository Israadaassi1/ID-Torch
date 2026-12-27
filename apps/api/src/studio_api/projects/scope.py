"""A project API key (FR-1.5) narrows every membership lookup to its project.

get_current_user records the key's project on the request's session. The hook
below then hides every other ProjectMember row from that session, so any
authorization check (session.get, select or join, present or future) sees a
non-member there and answers as it would to an outsider.

A session opened by hand does not inherit this: call limit_to_project on it."""

import uuid

from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import ORMExecuteState, Session, with_loader_criteria

from studio_api.models import ProjectMember

_KEY = "api_key_project_id"


def limit_to_project(session: AsyncSession, project_id: uuid.UUID) -> None:
    session.info[_KEY] = project_id


def key_project(session: AsyncSession) -> uuid.UUID | None:
    """The project the caller's API key is limited to; None for a signed-in user."""
    project_id: uuid.UUID | None = session.info.get(_KEY)
    return project_id


@event.listens_for(Session, "do_orm_execute")
def _hide_other_memberships(state: ORMExecuteState) -> None:
    project_id = state.session.info.get(_KEY)
    if project_id is not None and state.is_select:
        state.statement = state.statement.options(
            with_loader_criteria(
                ProjectMember, ProjectMember.project_id == project_id, include_aliases=True
            )
        )
