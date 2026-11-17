"""``ArqTaskQueue``: maps ``job_id`` to ``_job_id`` and queue errors to ``QueueUnavailable``."""

import asyncio
from typing import Any, cast

import pytest
from arq.connections import ArqRedis
from redis.exceptions import ConnectionError as RedisConnectionError

from qumind.core.errors import QueueUnavailable
from qumind.core.jobs.arq_queue import ArqTaskQueue, json_deserializer, json_serializer


class FakePool:
    def __init__(self, result: object = object(), error: Exception | None = None) -> None:
        self.result = result
        self.error = error
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    async def enqueue_job(self, name: str, *args: Any, **kwargs: Any) -> object:
        self.calls.append((name, args, kwargs))
        if self.error is not None:
            raise self.error
        return self.result


def _queue(pool: FakePool) -> ArqTaskQueue:
    return ArqTaskQueue(cast(ArqRedis, pool))


async def test_enqueue_maps_job_id_to_arq_job_id() -> None:
    pool = FakePool()

    accepted = await _queue(pool).enqueue("index_document", {"a": "1"}, job_id="index:x")

    assert accepted is True
    assert pool.calls == [("index_document", ({"a": "1"},), {"_job_id": "index:x"})]


async def test_enqueue_reports_a_dropped_duplicate_as_not_accepted() -> None:
    assert await _queue(FakePool(result=None)).enqueue("t", {}, job_id="x") is False


@pytest.mark.parametrize("error", [RedisConnectionError("down"), OSError("refused")])
async def test_enqueue_maps_backend_errors_to_queue_unavailable(error: Exception) -> None:
    with pytest.raises(QueueUnavailable):
        await _queue(FakePool(error=error)).enqueue("t", {})


async def test_enqueue_times_out_into_queue_unavailable() -> None:
    class HangingPool:
        async def enqueue_job(self, *args: Any, **kwargs: Any) -> object:
            await asyncio.Event().wait()
            return object()

    queue = ArqTaskQueue(cast(ArqRedis, HangingPool()), timeout_s=0.05)

    with pytest.raises(QueueUnavailable):
        async with asyncio.timeout(2):
            await queue.enqueue("t", {})


def test_json_serializer_round_trips_a_job_payload() -> None:
    payload = {"t": 1, "f": "x", "a": [{"k": "v"}], "k": {}, "et": 5}

    assert json_deserializer(json_serializer(payload)) == payload
