"""Auth flows: registration, login, refresh rotation with reuse detection, logout.

Refresh-token model (docs/08-security.md §2):
- tokens are opaque 256-bit secrets; only the SHA-256 hash is stored
- every use rotates: the presented row is revoked, a child row is created
  in the same family
- presenting an already-revoked token is treated as theft → the whole
  family is revoked
- except for a short grace after it was revoked: a page reloaded during a
  refresh still holds the old token. It gets a new pair, and every other live
  token of the family is revoked, so a family never has two
- logout revokes the whole family
"""

import hashlib
import secrets
import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.audit.service import audit
from studio_api.auth.passwords import hash_password, verify_password
from studio_api.auth.tokens import mint_access_token
from studio_api.errors import ApiError
from studio_api.ids import uuid7
from studio_api.models import ApiKey, RefreshToken, User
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
    # Held until the tokens are saved, so a password removed meanwhile
    # (drop_unverified_access) either stops this login or ends its session.
    current = await session.scalar(
        select(User.password_hash).where(User.id == user.id).with_for_update(read=True)
    )
    if current != user.password_hash:
        raise ApiError("auth.invalid_credentials", "Invalid email or password.", 401)
    return user


async def drop_unverified_access(session: AsyncSession, user: User) -> None:
    """Removes the password of an account whose email was never verified, and
    everything obtained with it: sessions, access tokens, sockets and API keys.
    Whoever set it may not be the owner of the address. The caller holds the
    user's row lock and commits."""
    user.password_hash = None
    user.session_epoch += 1
    await session.flush()
    for credential in (RefreshToken, ApiKey):
        await session.execute(
            update(credential)
            .where(credential.user_id == user.id, credential.revoked_at.is_(None))
            .values(revoked_at=_now())
        )


async def issue_token_pair(
    session: AsyncSession,
    user_id: uuid.UUID,
    user_agent: str | None,
    ip: str | None,
    family_id: uuid.UUID | None = None,
) -> tuple[str, str, int]:
    """Returns (access_token, refresh_token_plain, access_expires_in)."""
    settings = get_settings()
    epoch = await session.scalar(select(User.session_epoch).where(User.id == user_id))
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
    access, expires_in = mint_access_token(user_id, epoch or 0)
    return access, plain, expires_in


async def _lock_family(session: AsyncSession, family_id: uuid.UUID) -> None:
    """Serialises rotation and logout of one family until the next commit. A row
    lock would not do: a waiter would not see the child inserted meanwhile."""
    key = func.hashtextextended(str(family_id), 0)
    await session.execute(select(func.pg_advisory_xact_lock(key)))


async def _revoke_family(session: AsyncSession, family_id: uuid.UUID) -> None:
    """Revokes the live tokens; the others keep the time they were revoked."""
    await session.execute(
        update(RefreshToken)
        .where(RefreshToken.family_id == family_id, RefreshToken.revoked_at.is_(None))
        .values(revoked_at=_now())
    )


async def _within_grace(session: AsyncSession, row: RefreshToken) -> bool:
    """Whether a revoked token may still be exchanged: revoked a moment ago,
    not expired, and its family not ended (logout, reuse) since."""
    grace = timedelta(seconds=get_settings().refresh_reuse_grace_seconds)
    now = _now()
    if not grace or row.revoked_at is None or row.expires_at <= now:
        return False
    if now - row.revoked_at > grace:
        return False
    live = await session.scalar(
        select(RefreshToken.id)
        .where(RefreshToken.family_id == row.family_id, RefreshToken.revoked_at.is_(None))
        .limit(1)
    )
    return live is not None


async def rotate_refresh_token(
    session: AsyncSession,
    presented_plain: str,
    user_agent: str | None,
    ip: str | None,
) -> tuple[str, str, int]:
    """Validate + rotate. Returns a new (access, refresh, expires_in)."""
    token_hash = _hash_refresh(presented_plain)
    query = select(RefreshToken).where(RefreshToken.token_hash == token_hash)
    row = await session.scalar(query)

    if row is None:
        raise ApiError("auth.invalid_token", "Refresh token is invalid.", 401)

    await _lock_family(session, row.family_id)
    # Waits for drop_unverified_access, or makes it wait for the new token.
    await session.execute(
        select(User.id).where(User.id == row.user_id).with_for_update(read=True)
    )
    # Read again: whoever held a lock may have revoked it.
    row = (await session.scalars(query.execution_options(populate_existing=True))).one()
    reused = row.revoked_at is not None

    if reused and not await _within_grace(session, row):
        # Reuse of a rotated/revoked token → assume theft, kill the family.
        await _revoke_family(session, row.family_id)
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

    # The presented token, or on a grace refresh the child it was rotated into.
    await _revoke_family(session, row.family_id)
    # Its commit saves both and releases the lock.
    pair = await issue_token_pair(
        session, row.user_id, user_agent, ip, family_id=row.family_id
    )
    if reused:
        await audit(
            session, "auth.refresh_grace_used", actor_id=row.user_id,
            ip=ip, user_agent=user_agent,
            payload={"family_id": str(row.family_id)},
        )
    return pair


async def revoke_refresh_token(session: AsyncSession, presented_plain: str) -> None:
    """Logout: revoke the presented token's family (idempotent, never errors)."""
    family_id = await session.scalar(
        select(RefreshToken.family_id).where(
            RefreshToken.token_hash == _hash_refresh(presented_plain)
        )
    )
    if family_id is not None:
        await _lock_family(session, family_id)
        await _revoke_family(session, family_id)
        await session.commit()
