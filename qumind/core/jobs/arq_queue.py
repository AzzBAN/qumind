"""arq-backed ``TaskQueue`` (plan B1, D28).

The database is the source of truth for job state; Redis only carries work. ``job_id`` maps to
arq's ``_job_id``: arq drops an enqueue while that ID is queued or running, and also while a
*retained result* exists for it (default retention is an hour, failures included). Tasks are
therefore registered with ``keep_result=0`` (see ``qumind.worker.main``), so an ID is free the
moment its run ends and a D16 re-queue after a failed run is accepted. Messages are JSON, not
pickle: a worker never unpickles data from Redis.
"""

import asyncio
import json
from collections.abc import Mapping
from typing import Any, Final

from arq.connections import ArqRedis, RedisSettings
from arq.constants import default_queue_name
from redis.asyncio import ConnectionPool
from redis.exceptions import RedisError

from qumind.core.errors import QueueUnavailable
from qumind.core.observability import get_logger

__all__ = [
    "ArqQueueDepth",
    "ArqTaskQueue",
    "create_arq_pool",
    "json_deserializer",
    "json_serializer",
    "redis_settings_from_url",
]

_log = get_logger(__name__)

_JSON_SEPARATORS: Final = (",", ":")


def json_serializer(value: Any) -> bytes:  # noqa: ANN401  # arq hands over arbitrary job payloads
    return json.dumps(value, separators=_JSON_SEPARATORS, default=str).encode()


def json_deserializer(raw: bytes) -> dict[str, Any]:
    decoded: dict[str, Any] = json.loads(raw)
    return decoded


def create_arq_pool(
    url: str, *, connect_timeout_s: float | None = None, socket_timeout_s: float | None = None
) -> ArqRedis:
    """An ``ArqRedis`` that connects lazily and closes its connection pool with ``aclose``.

    Uses the same JSON serializers as the worker, so API and worker agree on the wire format.
    """
    client = ArqRedis(
        pool_or_conn=ConnectionPool.from_url(
            url, socket_connect_timeout=connect_timeout_s, socket_timeout=socket_timeout_s
        ),
        job_serializer=json_serializer,
        job_deserializer=json_deserializer,
    )
    client.auto_close_connection_pool = True
    return client


def redis_settings_from_url(url: str) -> RedisSettings:
    return RedisSettings.from_dsn(url)


class ArqTaskQueue:
    """Satisfies ``qumind.core.jobs.queue.TaskQueue``. Owns no connection: the caller creates
    the pool (``arq.create_pool``) and closes it.
    """

    def __init__(self, pool: ArqRedis, *, timeout_s: float | None = None) -> None:
        self._pool = pool
        self._timeout_s = timeout_s

    async def enqueue(
        self, name: str, args: Mapping[str, str], *, job_id: str | None = None
    ) -> bool:
        try:
            async with asyncio.timeout(self._timeout_s):
                job = await self._pool.enqueue_job(name, dict(args), _job_id=job_id)
        except (RedisError, OSError, TimeoutError) as error:
            _log.warning("queue_enqueue_failed", task=name, error_type=type(error).__name__)
            raise QueueUnavailable from error
        return job is not None


class ArqQueueDepth:
    """Satisfies ``qumind.core.observability.QueueDepthSource``: tasks waiting in arq's queue."""

    def __init__(self, redis: ArqRedis) -> None:
        self._redis = redis

    async def depth(self) -> int:
        return int(await self._redis.zcard(default_queue_name))
