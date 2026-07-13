"""Audit trail writer. Call for every privileged/security-relevant action."""

import uuid
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.models.audit import AuditLog


async def audit(
    session: AsyncSession,
    action: str,
    *,
    actor_id: uuid.UUID | None = None,
    target: str | None = None,
    ip: str | None = None,
    user_agent: str | None = None,
    payload: dict[str, Any] | None = None,
) -> None:
    session.add(
        AuditLog(
            actor_id=actor_id,
            action=action,
            target=target,
            ip=ip,
            user_agent=user_agent[:512] if user_agent else None,
            payload=payload or {},
        )
    )
    await session.commit()
