"""Fixed-window rate limiting on Redis (docs/05-api-spec.md §1, NFR-4).

Fail-open by design: if Redis is unreachable, requests are allowed —
availability beats strictness for the control plane.
"""

import logging
from dataclasses import dataclass

from studio_api.redis import get_redis

logger = logging.getLogger("studio.ratelimit")


@dataclass
class RateDecision:
    allowed: bool
    retry_after_seconds: int


async def check_rate_limit(
    scope: str, identifier: str, limit: int, window_seconds: int = 60
) -> RateDecision:
    key = f"rl:{scope}:{identifier}"
    try:
        redis = get_redis()
        count = await redis.incr(key)
        if count == 1:
            await redis.expire(key, window_seconds)
        if count > limit:
            ttl = await redis.ttl(key)
            return RateDecision(allowed=False, retry_after_seconds=max(int(ttl), 1))
        return RateDecision(allowed=True, retry_after_seconds=0)
    except Exception:  # noqa: BLE001 — fail open
        logger.warning("rate limit check failed; allowing request")
        return RateDecision(allowed=True, retry_after_seconds=0)
