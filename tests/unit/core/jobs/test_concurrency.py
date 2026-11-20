"""``gather_bounded``: bounded fan-out for pipeline steps that surfaces one error."""

import asyncio
from collections.abc import Awaitable, Callable

import pytest

from qumind.core.config import ModelRole
from qumind.core.jobs.concurrency import gather_bounded
from qumind.core.jobs.errors import JobCancelled
from qumind.core.llm.errors import ModelUnavailable


async def test_results_keep_call_order() -> None:
    async def value(n: int) -> int:
        for _ in range(5 - n):  # later calls finish first
            await asyncio.sleep(0)
        return n

    results = await gather_bounded(3, [lambda n=n: value(n) for n in range(5)])

    assert results == [0, 1, 2, 3, 4]


async def test_never_runs_more_than_the_limit_at_once() -> None:
    running = 0
    peak = 0

    async def tracked() -> None:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0)
        running -= 1

    await gather_bounded(2, [tracked for _ in range(6)])

    assert peak == 2


async def test_empty_calls_return_empty() -> None:
    assert await gather_bounded(4, []) == []


def _failing(error: Exception) -> Callable[[], Awaitable[None]]:
    async def call() -> None:
        raise error

    return call


@pytest.mark.parametrize(
    ("errors", "expected"),
    [
        ([ValueError("x")], ValueError),
        ([ValueError("x"), ModelUnavailable(ModelRole.GENERATOR, attempts=3)], ModelUnavailable),
        ([ModelUnavailable(ModelRole.GENERATOR, attempts=3), JobCancelled()], JobCancelled),
    ],
    ids=["plain", "model_unavailable_first", "cancel_first"],
)
async def test_one_error_surfaces_by_priority_never_a_group(
    errors: list[Exception], expected: type[Exception]
) -> None:
    with pytest.raises(expected):
        await gather_bounded(len(errors), [_failing(e) for e in errors])
