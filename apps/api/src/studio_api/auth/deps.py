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
        # owning user, and stashes the one project it may be used for so
        # projects/deps.py's require_project_role can enforce the scope
        # transparently to every existing project-scoped route.
        resolved = await authenticate_api_key(session, token)
        if resolved is None:
            raise ApiError("auth.invalid_token", "Invalid or revoked API key.", 401)
        api_key_user, project_id = resolved
        request.state.api_key_project_id = project_id
        return api_key_user

    user_id = verify_access_token(token)
    jwt_user = await session.scalar(
        select(User).where(User.id == user_id, User.deleted_at.is_(None))
    )
    if jwt_user is None:
        raise ApiError("auth.invalid_token", "User no longer exists.", 401)
    return jwt_user


CurrentUser = Annotated[User, Depends(get_current_user)]
