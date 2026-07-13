from typing import Annotated

from fastapi import APIRouter, Depends, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.auth import service
from studio_api.auth.deps import CurrentUser
from studio_api.auth.schemas import (
    LoginRequest,
    RefreshRequest,
    RegisterRequest,
    TokenPairResponse,
    UpdateMeRequest,
    UserResponse,
)
from studio_api.db import get_session

auth_router = APIRouter(prefix="/auth", tags=["auth"])
me_router = APIRouter(tags=["me"])

Session = Annotated[AsyncSession, Depends(get_session)]


def _client_meta(request: Request) -> tuple[str | None, str | None]:
    ua = request.headers.get("user-agent")
    ip = request.client.host if request.client else None
    return ua, ip


@auth_router.post("/register", status_code=status.HTTP_201_CREATED)
async def register(body: RegisterRequest, session: Session) -> UserResponse:
    user = await service.register_user(session, body.email, body.password, body.name)
    return UserResponse.model_validate(user)


@auth_router.post("/login")
async def login(body: LoginRequest, request: Request, session: Session) -> TokenPairResponse:
    ua, ip = _client_meta(request)
    user = await service.authenticate(session, body.email, body.password, ip, ua)
    access, refresh, expires_in = await service.issue_token_pair(session, user.id, ua, ip)
    return TokenPairResponse(access_token=access, refresh_token=refresh, expires_in=expires_in)


@auth_router.post("/refresh")
async def refresh(body: RefreshRequest, request: Request, session: Session) -> TokenPairResponse:
    ua, ip = _client_meta(request)
    access, new_refresh, expires_in = await service.rotate_refresh_token(
        session, body.refresh_token, ua, ip
    )
    return TokenPairResponse(
        access_token=access, refresh_token=new_refresh, expires_in=expires_in
    )


@auth_router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(body: RefreshRequest, session: Session) -> None:
    await service.revoke_refresh_token(session, body.refresh_token)


@me_router.get("/me")
async def get_me(user: CurrentUser) -> UserResponse:
    return UserResponse.model_validate(user)


@me_router.patch("/me")
async def update_me(body: UpdateMeRequest, user: CurrentUser, session: Session) -> UserResponse:
    for field, value in body.model_dump(exclude_unset=True).items():
        setattr(user, field, value)
    session.add(user)
    await session.commit()
    await session.refresh(user)
    return UserResponse.model_validate(user)
