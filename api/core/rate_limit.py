"""
Redis-backed fixed-window rate limiter as a FastAPI dependency.

Falls back to an in-process counter if Redis is unavailable, so the API stays
functional (degraded) in local/dev without Redis. Keyed by client IP + path.

Usage
-----
    from fastapi import Depends
    from api.core.rate_limit import RateLimiter

    @router.post("/x", dependencies=[Depends(RateLimiter(times=20, seconds=60))])
    def handler(): ...
"""

from __future__ import annotations

import logging
import time

from fastapi import HTTPException, Request, status

from api.core.config import settings

log = logging.getLogger("rate_limit")


class RateLimiter:
    """Fixed-window limiter: at most `times` requests per `seconds` per client."""

    def __init__(self, times: int, seconds: int, prefix: str = "rl") -> None:
        self.times = times
        self.seconds = seconds
        self.prefix = prefix
        self._redis = None  # None = not tried, False = unavailable
        self._mem: dict[str, tuple[int, float]] = {}

    def _get_redis(self):
        if self._redis is None:
            try:
                import redis

                client = redis.Redis.from_url(
                    settings.rate_limit_redis, decode_responses=True
                )
                client.ping()
                self._redis = client
            except Exception as exc:  # noqa: BLE001
                log.warning("Rate limiter Redis unavailable (%s); using in-memory.",
                            type(exc).__name__)
                self._redis = False
        return self._redis or None

    def _key(self, request: Request) -> str:
        ident = request.client.host if request.client else "anon"
        return f"{self.prefix}:{request.url.path}:{ident}"

    async def __call__(self, request: Request) -> None:
        key = self._key(request)
        redis_client = self._get_redis()

        if redis_client is not None:
            try:
                current = redis_client.incr(key)
                if current == 1:
                    redis_client.expire(key, self.seconds)
                if current > self.times:
                    ttl = redis_client.ttl(key)
                    self._reject(max(ttl, 1))
                return
            except HTTPException:
                raise
            except Exception as exc:  # noqa: BLE001 — fall back to memory
                log.warning("Redis limiter error (%s); falling back.", type(exc).__name__)

        # in-memory fallback
        now = time.time()
        count, reset = self._mem.get(key, (0, now + self.seconds))
        if now > reset:
            count, reset = 0, now + self.seconds
        count += 1
        self._mem[key] = (count, reset)
        if count > self.times:
            self._reject(int(reset - now))

    @staticmethod
    def _reject(retry_after: int) -> None:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please retry later.",
            headers={"Retry-After": str(retry_after)},
        )
