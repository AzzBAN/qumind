"""Bounded fan-out for pipeline steps (rules: never unbounded parallel model calls).

``gather_bounded`` runs calls under a semaphore inside one ``TaskGroup`` and returns their
results in call order. A failure cancels the rest, and the runner sees one plain exception,
never an ``ExceptionGroup``: a purge (``JobCancelled``) first, then a retryable model failure
(``ModelUnavailable``), then the first other error. The per-role concurrency cap of the model
gateway still applies on top of ``limit``.
"""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from typing import Final

from qumind.core.jobs.errors import JobCancelled
from qumind.core.llm.errors import ModelUnavailable

__all__ = ["gather_bounded"]

_ERROR_PRIORITY: Final = (JobCancelled, ModelUnavailable)


async def gather_bounded[T](limit: int, calls: Sequence[Callable[[], Awaitable[T]]]) -> list[T]:
    """Run ``calls`` with at most ``limit`` at once; results in call order."""
    slots = asyncio.Semaphore(limit)

    async def bounded(call: Callable[[], Awaitable[T]]) -> T:
        async with slots:
            return await call()

    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(bounded(call)) for call in calls]
    except ExceptionGroup as failed:
        raise _surfaced(failed) from failed
    return [task.result() for task in tasks]


def _surfaced(failed: ExceptionGroup[Exception]) -> Exception:
    """The one error the job runner should see from a failed batch."""
    leaves: list[Exception] = []
    pending: list[Exception] = [failed]
    while pending:
        error = pending.pop(0)
        if isinstance(error, ExceptionGroup):
            pending[:0] = list(error.exceptions)
        else:
            leaves.append(error)
    for kind in _ERROR_PRIORITY:
        match = next((e for e in leaves if isinstance(e, kind)), None)
        if match is not None:
            return match
    return leaves[0]
