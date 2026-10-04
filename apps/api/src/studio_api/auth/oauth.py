"""GitHub OAuth (FR-1.1, docs/08-security.md §3): authorization code flow
with PKCE, state verification, and provider-email-verification — hand-rolled
against the raw endpoints rather than via authlib (not an installable
dependency in this environment: no network-resolved lockfile regeneration
available here, and `uv sync --frozen` in CI would reject an unpinned add).
authlib was the security doc's suggested *implementation*, not an exposed
contract; what it actually specifies — PKCE, a verified state parameter,
verified provider emails — is what this module delivers.

Not a separate identity from password auth: an OAuth sign-in links to an
existing account by verified email if one exists (GitHub itself vouches for
the address's verification, which is exactly what makes this safe), so a
user who registered with a password and later uses "Sign in with GitHub"
on the same address gets one account, not two."""

import base64
import hashlib
import secrets
from typing import Any
from urllib.parse import urlencode

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.errors import ApiError
from studio_api.models import User
from studio_api.settings import get_settings

PROVIDER = "github"
AUTHORIZE_URL = "https://github.com/login/oauth/authorize"
TOKEN_URL = "https://github.com/login/oauth/access_token"
USER_URL = "https://api.github.com/user"
EMAILS_URL = "https://api.github.com/user/emails"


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


async def exchange_code_for_token(code: str, redirect_uri: str, code_verifier: str) -> str:
    settings = get_settings()
    async with httpx.AsyncClient(timeout=10) as client:
        response = await client.post(
            TOKEN_URL,
            data={
                "client_id": settings.github_client_id,
                "client_secret": settings.github_client_secret,
                "code": code,
                "redirect_uri": redirect_uri,
                "code_verifier": code_verifier,
            },
            headers={"Accept": "application/json"},
        )
    response.raise_for_status()
    body = response.json()
    access_token = body.get("access_token")
    if not access_token:
        raise ApiError("auth.oauth_failed", "GitHub did not return an access token.", 502)
    return str(access_token)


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


async def find_or_create_oauth_user(
    session: AsyncSession, provider: str, profile: dict[str, Any]
) -> User:
    linked_user: User | None = await session.scalar(
        select(User).where(User.oauth_provider == provider, User.oauth_subject == profile["id"])
    )
    if linked_user is not None:
        return linked_user

    existing_user: User | None = await session.scalar(
        select(User).where(User.email == profile["email"], User.deleted_at.is_(None))
    )
    if existing_user is not None:
        existing_user.oauth_provider = provider
        existing_user.oauth_subject = profile["id"]
        session.add(existing_user)
        await session.commit()
        await session.refresh(existing_user)
        return existing_user

    user = User(
        email=profile["email"],
        name=profile["name"][:120],
        avatar_url=profile["avatar_url"],
        oauth_provider=provider,
        oauth_subject=profile["id"],
    )
    session.add(user)
    await session.commit()
    await session.refresh(user)
    return user
