from collections.abc import Awaitable, Callable
from typing import Annotated, Any
from urllib.parse import urlencode

import httpx
from fastapi import APIRouter, Depends, Query, Request, status
from fastapi.responses import RedirectResponse
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.audit.service import audit
from studio_api.auth import service
from studio_api.auth.deps import CurrentUser
from studio_api.auth.oauth import (
    GOOGLE_PROVIDER,
    build_authorize_url,
    build_google_authorize_url,
    exchange_code_for_token,
    exchange_google_code,
    fetch_github_profile,
    fetch_google_profile,
    find_or_create_oauth_user,
    generate_pkce_pair,
)
from studio_api.auth.oauth import (
    PROVIDER as GITHUB_PROVIDER,
)
from studio_api.auth.schemas import (
    LoginRequest,
    RefreshRequest,
    RegisterRequest,
    TokenPairResponse,
    UpdateMeRequest,
    UserResponse,
)
from studio_api.auth.tokens import (
    OAUTH_STATE_TTL_SECONDS,
    mint_oauth_state,
    verify_oauth_state,
)
from studio_api.db import get_session
from studio_api.errors import ApiError
from studio_api.settings import get_settings

auth_router = APIRouter(prefix="/auth", tags=["auth"])
me_router = APIRouter(tags=["me"])

Session = Annotated[AsyncSession, Depends(get_session)]
OAuthClient = Annotated[
    str, Query(max_length=64, description="Returned with the tokens, to match them to this call.")
]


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


def _redirect_uri(provider: str) -> str:
    return f"{get_settings().api_base_url}/api/v1/auth/oauth/{provider}/callback"


def _verifier_cookie(provider: str) -> dict[str, Any]:
    """Holds the PKCE verifier while the browser is at the provider. Lax, as the
    provider's redirect back is a cross-site navigation. `__Host-` stops another
    subdomain from planting one; browsers accept it over https only."""
    secure = get_settings().api_base_url.startswith("https://")
    return {
        "key": f"{'__Host-' if secure else ''}studio-oauth-{provider}",
        "path": "/",
        "secure": secure,
        "httponly": True,
        "samesite": "lax",
    }


def _login_page(error: str) -> RedirectResponse:
    """The browser is on its way to or from the provider, so an error must be a
    page, not an API response."""
    return RedirectResponse(
        f"{get_settings().web_base_url}/login?error={error}", status_code=status.HTTP_302_FOUND
    )


def _start_oauth(
    provider: str, client_id: str, build_url: Callable[[str, str, str], str], client: str
) -> RedirectResponse:
    if not client_id:
        return _login_page("oauth_not_configured")
    code_verifier, code_challenge = generate_pkce_pair()
    state = mint_oauth_state(provider, code_challenge, client)
    url = build_url(_redirect_uri(provider), state, code_challenge)
    response = RedirectResponse(url, status_code=status.HTTP_302_FOUND)
    response.set_cookie(
        value=code_verifier, max_age=OAUTH_STATE_TTL_SECONDS, **_verifier_cookie(provider)
    )
    return response


async def _finish_oauth(
    provider: str,
    code: str,
    state: str,
    request: Request,
    session: AsyncSession,
    exchange: Callable[[str, str, str], Awaitable[str]],
    fetch_profile: Callable[[str], Awaitable[dict[str, Any]]],
) -> RedirectResponse:
    """Hands tokens to the SPA via the redirect URL's fragment (never sent
    to a server, never in a Referer header)."""
    if not code:  # the user pressed Cancel: the provider sends `error` instead
        return _login_page("oauth_failed")
    try:
        cookie = _verifier_cookie(provider)
        code_verifier = request.cookies.get(cookie["key"], "")
        client = verify_oauth_state(provider, state, code_verifier)
        access_token = await exchange(code, _redirect_uri(provider), code_verifier)
        profile = await fetch_profile(access_token)
        user, password_removed = await find_or_create_oauth_user(session, provider, profile)
    except (ApiError, httpx.HTTPError):
        return _login_page("oauth_failed")

    ua, ip = _client_meta(request)
    access, refresh, expires_in = await service.issue_token_pair(session, user.id, ua, ip)
    values = {
        "access_token": access,
        "refresh_token": refresh,
        "expires_in": expires_in,
        "client": client,
    }
    if password_removed:
        values["password_removed"] = 1
        await audit(
            session, "auth.unverified_password_removed", actor_id=user.id, ip=ip, user_agent=ua,
            payload={"provider": provider},
        )
    fragment = urlencode(values)
    response = RedirectResponse(
        f"{get_settings().web_base_url}/oauth/callback#{fragment}",
        status_code=status.HTTP_302_FOUND,
    )
    response.delete_cookie(**cookie)
    return response


@auth_router.get("/oauth/github/login")
async def github_oauth_login(client: OAuthClient = "") -> RedirectResponse:
    return _start_oauth(
        GITHUB_PROVIDER, get_settings().github_client_id, build_authorize_url, client
    )


@auth_router.get("/oauth/github/callback")
async def github_oauth_callback(
    request: Request, session: Session, code: str = "", state: str = ""
) -> RedirectResponse:
    return await _finish_oauth(
        GITHUB_PROVIDER, code, state, request, session,
        exchange_code_for_token, fetch_github_profile,
    )


@auth_router.get("/oauth/google/login")
async def google_oauth_login(client: OAuthClient = "") -> RedirectResponse:
    return _start_oauth(
        GOOGLE_PROVIDER, get_settings().google_client_id, build_google_authorize_url, client
    )


@auth_router.get("/oauth/google/callback")
async def google_oauth_callback(
    request: Request, session: Session, code: str = "", state: str = ""
) -> RedirectResponse:
    return await _finish_oauth(
        GOOGLE_PROVIDER, code, state, request, session,
        exchange_google_code, fetch_google_profile,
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
