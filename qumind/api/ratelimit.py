"""Per-client-app fixed-window rate limit (spec A8; plan P1-45).

One Redis counter per ``(client app, window)``. The limit is per client app, never per
namespace or IP. Ruling: if Redis is unreachable the limiter **fails open** (the request is
served and a warning is logged), because rate limiting is abuse protection, not a correctness
or isolation control, and Redis is also a hard dependency of the queue and ``/readyz``.
"""

import asyncio
import math
import time
import uuid
from collections.abc import Callable
from typing import Annotated, ClassVar, Protocol

from fastapi import Depends, Request
from redis.asyncio import Redis
from redis.exceptions import RedisError

from qumind.api.deps import require_client_app
from qumind.core.auth.schemas import ClientApp
from qumind.core.config import RateLimitSettings
from qumind.core.errors import QumindError
from qumind.core.observability import get_logger

KEY_PREFIX = "qumind:ratelimit"

log = get_logger("qumind.api.ratelimit")


class RateLimited(QumindError):  # noqa: N818  # mirrors NamespaceFrozen naming
    """The client app used up its quota for the current window (HTTP 429)."""

    code: ClassVar[str] = "rate_limited"
    default_message: ClassVar[str] = "Too many requests; retry later"

    def __init__(self, retry_after_s: int) -> None:
        super().__init__(data={"retry_after_s": retry_after_s})
        self.retry_after_s = retry_after_s


class WindowCounter(Protocol):
    async def increment(self, key: str, ttl_s: int) -> int:
        """Atomically add one to ``key`` (expiring after ``ttl_s``) and return the new count."""
        ...


class RedisWindowCounter:
    def __init__(self, client: Redis) -> None:
        self._client = client

    async def increment(self, key: str, ttl_s: int) -> int:
        async with self._client.pipeline(transaction=True) as pipe:
            pipe.incr(key)
            pipe.expire(key, ttl_s)
            count, _ = await pipe.execute()
        return int(count)


class RateLimiter:
    def __init__(
        self,
        counter: WindowCounter,
        settings: RateLimitSettings,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._counter = counter
        self._settings = settings
        self._clock = clock

    async def check(self, client_app_id: uuid.UUID) -> None:
        """Count one request; raise ``RateLimited`` past the limit. Fails open on Redis errors."""
        if not self._settings.enabled:
            return
        window_s = self._settings.window_s
        now = self._clock()
        window = int(now // window_s)
        key = f"{KEY_PREFIX}:{client_app_id}:{window}"
        try:
            async with asyncio.timeout(self._settings.check_timeout_s):
                count = await self._counter.increment(key, window_s)
        except (RedisError, OSError, TimeoutError) as exc:
            log.warning("rate_limit_unavailable", error_type=type(exc).__name__)
            return
        if count > self._settings.limit:
            retry_after = max(1, math.ceil((window + 1) * window_s - now))
            raise RateLimited(retry_after)


async def enforce_rate_limit(
    request: Request,
    client_app: Annotated[ClientApp, Depends(require_client_app)],
) -> None:
    """Router dependency; runs after API-key auth (it depends on it), so bad keys cost nothing."""
    limiter: RateLimiter | None = request.app.state.rate_limiter
    if limiter is not None:
        await limiter.check(client_app.id)
