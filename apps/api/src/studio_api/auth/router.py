from typing import Annotated
from urllib.parse import urlencode

import httpx
from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import RedirectResponse
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.auth import service
from studio_api.auth.deps import CurrentUser
from studio_api.auth.oauth import (
    PROVIDER as GITHUB_PROVIDER,
)
from studio_api.auth.oauth import (
    build_authorize_url,
    exchange_code_for_token,
    fetch_github_profile,
    find_or_create_oauth_user,
    generate_pkce_pair,
)
from studio_api.auth.schemas import (
    LoginRequest,
    RefreshRequest,
    RegisterRequest,
    TokenPairResponse,
    UpdateMeRequest,
    UserResponse,
)
from studio_api.auth.tokens import mint_oauth_state, verify_oauth_state
from studio_api.db import get_session
from studio_api.errors import ApiError
from studio_api.settings import get_settings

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


def _github_redirect_uri() -> str:
    return f"{get_settings().api_base_url}/api/v1/auth/oauth/github/callback"


@auth_router.get("/oauth/github/login")
async def github_oauth_login() -> RedirectResponse:
    settings = get_settings()
    if not settings.github_client_id:
        raise ApiError("auth.oauth_not_configured", "GitHub sign-in is not configured.", 503)
    code_verifier, code_challenge = generate_pkce_pair()
    state = mint_oauth_state(GITHUB_PROVIDER, code_verifier)
    url = build_authorize_url(_github_redirect_uri(), state, code_challenge)
    return RedirectResponse(url, status_code=status.HTTP_302_FOUND)


@auth_router.get("/oauth/github/callback")
async def github_oauth_callback(
    code: str, state: str, request: Request, session: Session
) -> RedirectResponse:
    """Hands tokens to the SPA via the redirect URL's fragment (never sent
    to a server, never in a Referer header) rather than a JSON response —
    the browser is mid-redirect from GitHub and must land on a page, not an
    API response."""
    settings = get_settings()
    login_page = f"{settings.web_base_url}/login"
    try:
        code_verifier = verify_oauth_state(GITHUB_PROVIDER, state)
        access_token = await exchange_code_for_token(code, _github_redirect_uri(), code_verifier)
        profile = await fetch_github_profile(access_token)
        user = await find_or_create_oauth_user(session, GITHUB_PROVIDER, profile)
    except (ApiError, httpx.HTTPError):
        return RedirectResponse(
            f"{login_page}?error=oauth_failed", status_code=status.HTTP_302_FOUND
        )

    ua, ip = _client_meta(request)
    access, refresh, expires_in = await service.issue_token_pair(session, user.id, ua, ip)
    fragment = urlencode(
        {"access_token": access, "refresh_token": refresh, "expires_in": expires_in}
    )
    return RedirectResponse(
        f"{settings.web_base_url}/oauth/callback#{fragment}", status_code=status.HTTP_302_FOUND
    )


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
