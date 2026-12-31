"""Per-user, per-project API keys for programmatic access (FR-1.5).

Not a separate identity: a key always resolves back to its owning user
(authenticate_api_key), so it can never grant more than that user's own
current ProjectMember role on the one project it's scoped to — enforced for
every route at once by projects/scope.py."""

import hashlib
import secrets
import uuid
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.audit.service import audit
from studio_api.errors import ApiError
from studio_api.models import ApiKey, User

API_KEY_PREFIX = "psa_"


def _now() -> datetime:
    return datetime.now(UTC)


async def create_api_key(
    session: AsyncSession, user_id: uuid.UUID, project_id: uuid.UUID, name: str
) -> tuple[ApiKey, str]:
    plain = API_KEY_PREFIX + secrets.token_urlsafe(32)
    key = ApiKey(
        user_id=user_id,
        project_id=project_id,
        name=name.strip(),
        key_hash=hashlib.sha256(plain.encode()).hexdigest(),
    )
    session.add(key)
    await session.commit()
    await session.refresh(key)
    # Never the plaintext/hash in the audit payload — only that a key was minted.
    await audit(
        session,
        "apikey.created",
        actor_id=user_id,
        target=f"project:{project_id}",
        payload={"key_id": str(key.id), "name": key.name},
    )
    return key, plain


async def list_api_keys(
    session: AsyncSession, user_id: uuid.UUID, project_id: uuid.UUID
) -> list[ApiKey]:
    """Never the hash or plaintext — just what's needed to recognize and
    manage a key (name, when it was minted/last used, whether it's
    revoked). Scoped to the caller's own keys, not every member's."""
    rows = await session.scalars(
        select(ApiKey)
        .where(ApiKey.user_id == user_id, ApiKey.project_id == project_id)
        .order_by(ApiKey.created_at.desc())
    )
    return list(rows.all())


async def revoke_api_key(
    session: AsyncSession, user_id: uuid.UUID, project_id: uuid.UUID, key_id: uuid.UUID
) -> ApiKey:
    key = await session.get(ApiKey, key_id)
    if key is None or key.user_id != user_id or key.project_id != project_id:
        raise ApiError("resource.not_found", "API key not found.", 404)
    if key.revoked_at is not None:
        raise ApiError("resource.conflict", "Key already revoked.", 409)
    key.revoked_at = _now()
    session.add(key)
    await session.commit()
    await session.refresh(key)
    await audit(
        session,
        "apikey.revoked",
        actor_id=user_id,
        target=f"project:{project_id}",
        payload={"key_id": str(key.id), "name": key.name},
    )
    return key


async def authenticate_api_key(
    session: AsyncSession, presented: str
) -> tuple[User, uuid.UUID] | None:
    """Resolves a presented key to its owning (still-active) user plus the
    one project it's scoped to. Bumps last_used_at best-effort-adjacent —
    this is the actual auth path, so a stale timestamp is far preferable to
    failing the request over it."""
    key_hash = hashlib.sha256(presented.encode()).hexdigest()
    key = await session.scalar(
        select(ApiKey).where(ApiKey.key_hash == key_hash, ApiKey.revoked_at.is_(None))
    )
    if key is None:
        return None
    user = await session.scalar(
        select(User).where(User.id == key.user_id, User.deleted_at.is_(None))
    )
    if user is None:
        return None
    session.info["api_key_id"] = key.id  # a websocket ticket must be revocable
    key.last_used_at = _now()
    session.add(key)
    await session.commit()
    return user, key.project_id
