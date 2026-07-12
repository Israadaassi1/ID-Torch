"""FastAPI dependencies for authenticated routes."""

from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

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
    user_id = verify_access_token(auth_header[7:].strip())
    user = await session.scalar(
        select(User).where(User.id == user_id, User.deleted_at.is_(None))
    )
    if user is None:
        raise ApiError("auth.invalid_token", "User no longer exists.", 401)
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]
