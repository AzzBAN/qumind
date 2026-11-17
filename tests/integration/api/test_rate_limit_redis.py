"""The Redis counter behind the rate limiter, against a real Redis."""

import asyncio
from collections.abc import AsyncIterator, Iterator

import pytest
from redis.asyncio import Redis
from testcontainers.community.redis import RedisContainer

from qumind.api.ratelimit import RedisWindowCounter

pytestmark = pytest.mark.integration

REDIS_IMAGE = "redis:7-alpine"
REDIS_PORT = 6379
TTL_S = 30


@pytest.fixture(scope="module")
def redis_url() -> Iterator[str]:
    with RedisContainer(REDIS_IMAGE) as container:
        host = container.get_container_host_ip()
        yield f"redis://{host}:{container.get_exposed_port(REDIS_PORT)}/0"


@pytest.fixture
async def redis(redis_url: str) -> AsyncIterator[Redis]:
    client = Redis.from_url(redis_url)
    await client.flushall()
    try:
        yield client
    finally:
        await client.flushall()
        await client.aclose()


async def test_increment_counts_per_key_and_sets_expiry(redis: Redis) -> None:
    counter = RedisWindowCounter(redis)

    first = await counter.increment("k1", TTL_S)
    second = await counter.increment("k1", TTL_S)
    other = await counter.increment("k2", TTL_S)

    assert (first, second, other) == (1, 2, 1)
    assert 0 < await redis.ttl("k1") <= TTL_S


async def test_concurrent_increments_are_atomic(redis: Redis) -> None:
    counter = RedisWindowCounter(redis)

    results = await asyncio.gather(*(counter.increment("k", TTL_S) for _ in range(20)))

    assert sorted(results) == list(range(1, 21))
