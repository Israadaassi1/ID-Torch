"""Auth flows: registration, login, refresh rotation with reuse detection, logout.

Refresh-token model (docs/08-security.md §2):
- tokens are opaque 256-bit secrets; only the SHA-256 hash is stored
- every use rotates: the presented row is revoked, a child row is created
  in the same family
- presenting an already-revoked token is treated as theft → the whole
  family is revoked
"""

import hashlib
import secrets
import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.audit.service import audit
from studio_api.auth.passwords import hash_password, verify_password
from studio_api.auth.tokens import mint_access_token
from studio_api.errors import ApiError
from studio_api.ids import uuid7
from studio_api.models import RefreshToken, User
from studio_api.settings import get_settings

REFRESH_PREFIX = "psr_"  # helps ops identify leaked tokens


def _hash_refresh(plain: str) -> str:
    return hashlib.sha256(plain.encode()).hexdigest()


def _now() -> datetime:
    return datetime.now(UTC)


async def register_user(session: AsyncSession, email: str, password: str, name: str) -> User:
    email = email.strip().lower()
    existing = await session.scalar(select(User.id).where(User.email == email))
    if existing is not None:
        raise ApiError("resource.conflict", "An account with this email already exists.", 409)
    user = User(email=email, password_hash=hash_password(password), name=name.strip())
    session.add(user)
    await session.commit()
    await session.refresh(user)
    return user


async def authenticate(
    session: AsyncSession,
    email: str,
    password: str,
    ip: str | None = None,
    user_agent: str | None = None,
) -> User:
    email = email.strip().lower()
    user = await session.scalar(
        select(User).where(User.email == email, User.deleted_at.is_(None))
    )
    # Verify against a dummy hash on unknown users to keep timing uniform.
    if user is None or user.password_hash is None:
        verify_password(password, hash_password("timing-equalizer"))
        await audit(
            session, "auth.login_failed", ip=ip, user_agent=user_agent,
            payload={"email": email, "reason": "unknown_user"},
        )
        raise ApiError("auth.invalid_credentials", "Invalid email or password.", 401)
    if not verify_password(password, user.password_hash):
        await audit(
            session, "auth.login_failed", actor_id=user.id, ip=ip, user_agent=user_agent,
            payload={"email": email, "reason": "bad_password"},
        )
        raise ApiError("auth.invalid_credentials", "Invalid email or password.", 401)
    return user


async def issue_token_pair(
    session: AsyncSession,
    user_id: uuid.UUID,
    user_agent: str | None,
    ip: str | None,
    family_id: uuid.UUID | None = None,
) -> tuple[str, str, int]:
    """Returns (access_token, refresh_token_plain, access_expires_in)."""
    settings = get_settings()
    plain = REFRESH_PREFIX + secrets.token_urlsafe(48)
    row = RefreshToken(
        user_id=user_id,
        family_id=family_id or uuid7(),
        token_hash=_hash_refresh(plain),
        expires_at=_now() + timedelta(days=settings.refresh_token_ttl_days),
        user_agent=user_agent[:512] if user_agent else None,
        ip=ip,
    )
    session.add(row)
    await session.commit()
    access, expires_in = mint_access_token(user_id)
    return access, plain, expires_in


async def rotate_refresh_token(
    session: AsyncSession,
    presented_plain: str,
    user_agent: str | None,
    ip: str | None,
) -> tuple[str, str, int]:
    """Validate + rotate. Returns a new (access, refresh, expires_in)."""
    token_hash = _hash_refresh(presented_plain)
    row = await session.scalar(select(RefreshToken).where(RefreshToken.token_hash == token_hash))

    if row is None:
        raise ApiError("auth.invalid_token", "Refresh token is invalid.", 401)

    if row.revoked_at is not None:
        # Reuse of a rotated/revoked token → assume theft, kill the family.
        await session.execute(
            update(RefreshToken)
            .where(RefreshToken.family_id == row.family_id, RefreshToken.revoked_at.is_(None))
            .values(revoked_at=_now())
        )
        await session.commit()
        await audit(
            session, "auth.refresh_reuse_detected", actor_id=row.user_id,
            ip=ip, user_agent=user_agent,
            payload={"family_id": str(row.family_id)},
        )
        raise ApiError(
            "auth.refresh_reused",
            "Refresh token reuse detected; all sessions in this chain were revoked.",
            401,
        )

    if row.expires_at <= _now():
        raise ApiError("auth.token_expired", "Refresh token has expired.", 401)

    row.revoked_at = _now()
    await session.flush()
    return await issue_token_pair(session, row.user_id, user_agent, ip, family_id=row.family_id)


async def revoke_refresh_token(session: AsyncSession, presented_plain: str) -> None:
    """Logout: revoke the presented token (idempotent, never errors)."""
    await session.execute(
        update(RefreshToken)
        .where(
            RefreshToken.token_hash == _hash_refresh(presented_plain),
            RefreshToken.revoked_at.is_(None),
        )
        .values(revoked_at=_now())
    )
    await session.commit()
