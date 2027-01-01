"""FastAPI dependencies for authenticated routes."""

from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.apikeys.service import API_KEY_PREFIX, authenticate_api_key
from studio_api.auth.tokens import verify_access_token
from studio_api.db import get_session
from studio_api.errors import ApiError
from studio_api.models import User
from studio_api.projects.scope import limit_to_project

# A project key is not a login: these act on the account, hand out access that
# would outlive the key, or can't be undone. Approving the assistant's plan is
# the human check on its actions, so it needs a person too.
# Named by handler: route paths carry their prefix in some FastAPI versions only.
_SIGNED_IN_ONLY = {
    "studio_api.projects.router.create_project",
    "studio_api.auth.router.update_me",
    "studio_api.projects.router.accept_invitation",
    "studio_api.projects.router.create_api_key",
    "studio_api.projects.router.revoke_api_key",
    "studio_api.projects.router.invite_member",
    "studio_api.projects.router.change_member_role",
    "studio_api.projects.router.remove_member",
    "studio_api.projects.router.delete_project",
    "studio_api.deploy.router.create_key",
    "studio_api.deploy.router.revoke_key",
    "studio_api.agent.router.approve_plan",
}


def _handler_name(request: Request) -> str:
    handler = request.scope.get("endpoint")
    return f"{getattr(handler, '__module__', '')}.{getattr(handler, '__name__', '')}"


async def get_current_user(
    request: Request,
    session: Annotated[AsyncSession, Depends(get_session)],
) -> User:
    auth_header = request.headers.get("authorization", "")
    if not auth_header.lower().startswith("bearer "):
        raise ApiError("auth.missing_token", "Missing bearer token.", 401)
    token = auth_header[7:].strip()

    if token.startswith(API_KEY_PREFIX):
        # FR-1.5: a personal, project-scoped credential — resolves to its
        # owning user, limited to one project (projects/scope.py).
        resolved = await authenticate_api_key(session, token)
        if resolved is None:
            raise ApiError("auth.invalid_token", "Invalid or revoked API key.", 401)
        api_key_user, project_id = resolved
        limit_to_project(session, project_id)
        if _handler_name(request) in _SIGNED_IN_ONLY:
            raise ApiError(
                "rbac.forbidden", "This action requires signing in, not an API key.", 403
            )
        return api_key_user

    user_id, epoch = verify_access_token(token)
    jwt_user = await session.scalar(
        select(User).where(User.id == user_id, User.deleted_at.is_(None))
    )
    if jwt_user is None:
        raise ApiError("auth.invalid_token", "User no longer exists.", 401)
    if jwt_user.session_epoch != epoch:
        raise ApiError("auth.invalid_token", "This session was ended.", 401)
    return jwt_user


CurrentUser = Annotated[User, Depends(get_current_user)]
