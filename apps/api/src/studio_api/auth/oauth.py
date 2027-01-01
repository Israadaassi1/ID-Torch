"""GitHub and Google sign-in (FR-1.1, docs/08-security.md §3): authorization
code flow with PKCE, a verified state parameter and verified provider emails,
written against the providers' own endpoints.

Not a separate identity from password auth: a sign-in links to an existing
account by verified email if one exists (the provider vouches for the address),
so a user who registered with a password and later uses "Continue with GitHub"
on the same address gets one account, not two. Registering does not verify the
email, so the first link removes the password and ends its sessions: someone
else may have registered the address. Once linked, the provider's own
id finds the account, so a changed email does not matter."""

import base64
import hashlib
import secrets
from typing import Any
from urllib.parse import urlencode

import httpx
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.auth.service import drop_unverified_access
from studio_api.errors import ApiError
from studio_api.models import OAuthIdentity, User
from studio_api.settings import get_settings

PROVIDER = "github"
AUTHORIZE_URL = "https://github.com/login/oauth/authorize"
TOKEN_URL = "https://github.com/login/oauth/access_token"
USER_URL = "https://api.github.com/user"
EMAILS_URL = "https://api.github.com/user/emails"

# From https://accounts.google.com/.well-known/openid-configuration
GOOGLE_PROVIDER = "google"
GOOGLE_AUTHORIZE_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"


def generate_pkce_pair() -> tuple[str, str]:
    """(code_verifier, code_challenge), RFC 7636 S256 method."""
    verifier = secrets.token_urlsafe(64)[:128]  # spec: 43-128 chars
    digest = hashlib.sha256(verifier.encode()).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    return verifier, challenge


def build_authorize_url(redirect_uri: str, state: str, code_challenge: str) -> str:
    params = {
        "client_id": get_settings().github_client_id,
        "redirect_uri": redirect_uri,
        "state": state,
        "scope": "read:user user:email",
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    }
    return f"{AUTHORIZE_URL}?{urlencode(params)}"


def build_google_authorize_url(redirect_uri: str, state: str, code_challenge: str) -> str:
    params = {
        "client_id": get_settings().google_client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        # Otherwise a browser signed in to one Google account never offers another.
        "prompt": "select_account",
    }
    return f"{GOOGLE_AUTHORIZE_URL}?{urlencode(params)}"


def _select_verified_email(
    primary_email: str | None, emails: list[dict[str, Any]]
) -> str | None:
    """The best verified email to sign in with. GitHub's /user only
    includes an email when the user has made it public; most keep it
    private, which is exactly why /user/emails exists as a fallback —
    checked here for a verified primary first, then any verified address."""
    if primary_email:
        return primary_email
    verified_primary = next(
        (e["email"] for e in emails if e.get("primary") and e.get("verified")), None
    )
    if verified_primary:
        return str(verified_primary)
    found = next((e["email"] for e in emails if e.get("verified")), None)
    return str(found) if found is not None else None


async def _exchange(url: str, provider_name: str, form: dict[str, str]) -> str:
    async with httpx.AsyncClient(timeout=10) as client:
        response = await client.post(url, data=form, headers={"Accept": "application/json"})
    response.raise_for_status()
    access_token = response.json().get("access_token")
    if not access_token:
        raise ApiError(
            "auth.oauth_failed", f"{provider_name} did not return an access token.", 502
        )
    return str(access_token)


async def exchange_code_for_token(code: str, redirect_uri: str, code_verifier: str) -> str:
    settings = get_settings()
    return await _exchange(
        TOKEN_URL,
        "GitHub",
        {
            "client_id": settings.github_client_id,
            "client_secret": settings.github_client_secret,
            "code": code,
            "redirect_uri": redirect_uri,
            "code_verifier": code_verifier,
        },
    )


async def exchange_google_code(code: str, redirect_uri: str, code_verifier: str) -> str:
    settings = get_settings()
    return await _exchange(
        GOOGLE_TOKEN_URL,
        "Google",
        {
            "grant_type": "authorization_code",
            "client_id": settings.google_client_id,
            "client_secret": settings.google_client_secret,
            "code": code,
            "redirect_uri": redirect_uri,
            "code_verifier": code_verifier,
        },
    )


async def fetch_github_profile(access_token: str) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {access_token}", "Accept": "application/json"}
    async with httpx.AsyncClient(timeout=10) as client:
        user_resp = await client.get(USER_URL, headers=headers)
        user_resp.raise_for_status()
        profile = user_resp.json()

        email = profile.get("email")
        emails: list[dict[str, Any]] = []
        if not email:
            emails_resp = await client.get(EMAILS_URL, headers=headers)
            emails_resp.raise_for_status()
            emails = emails_resp.json()

    verified_email = _select_verified_email(email, emails)
    if not verified_email:
        raise ApiError(
            "auth.oauth_email_unverified",
            "Your GitHub account has no verified email address.",
            403,
        )
    return {
        "id": str(profile["id"]),
        "name": (profile.get("name") or profile.get("login") or "GitHub user").strip(),
        "avatar_url": profile.get("avatar_url"),
        "email": verified_email.strip().lower(),
    }


async def fetch_google_profile(access_token: str) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=10) as client:
        response = await client.get(
            GOOGLE_USERINFO_URL, headers={"Authorization": f"Bearer {access_token}"}
        )
    response.raise_for_status()
    claims = response.json()
    email = claims.get("email")
    if not email or claims.get("email_verified") is not True:
        raise ApiError(
            "auth.oauth_email_unverified",
            "Your Google account has no verified email address.",
            403,
        )
    return {
        "id": str(claims["sub"]),
        "name": (claims.get("name") or "Google user").strip(),
        "avatar_url": claims.get("picture"),
        "email": email.strip().lower(),
    }


async def _link_or_create(
    session: AsyncSession, provider: str, profile: dict[str, Any]
) -> tuple[User, bool]:
    identity = await session.get(OAuthIdentity, (provider, profile["id"]))
    if identity is not None:
        linked = await session.get(User, identity.user_id)
        if linked is None or linked.deleted_at is not None:
            raise ApiError("auth.oauth_failed", "This account no longer exists.", 403)
        return linked, False

    user: User | None = await session.scalar(
        select(User)
        .where(User.email == profile["email"], User.deleted_at.is_(None))
        .with_for_update()
    )
    password_removed = False
    if user is None:
        user = User(
            email=profile["email"], name=profile["name"][:120], avatar_url=profile["avatar_url"]
        )
        session.add(user)
        await session.flush()
    elif user.password_hash is not None and not await session.scalar(
        select(OAuthIdentity.subject).where(OAuthIdentity.user_id == user.id).limit(1)
    ):
        await drop_unverified_access(session, user)
        password_removed = True
    session.add(OAuthIdentity(provider=provider, subject=profile["id"], user_id=user.id))
    await session.commit()
    await session.refresh(user)
    return user, password_removed


async def find_or_create_oauth_user(
    session: AsyncSession, provider: str, profile: dict[str, Any]
) -> tuple[User, bool]:
    """The user, and whether this sign-in removed an unverified password."""
    for _ in range(3):  # at most two clashes: on the new email, then on the new link
        try:
            return await _link_or_create(session, provider, profile)
        except IntegrityError:
            # Another sign-in for the same person got there first: read its rows.
            await session.rollback()
    raise ApiError("auth.oauth_failed", "This email can't be used to sign in.", 409)
