"""Task queue contract and an in-memory implementation for tests (spec D28).

``enqueue`` takes an optional deterministic ``job_id``; an enqueue whose ID is already queued
or running is dropped and reported as not accepted. Finishing a task, successfully or not,
releases its ID at once, so a later enqueue of the same ID is accepted.
"""

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class Task:
    name: str
    args: Mapping[str, str]
    job_id: str | None = None


class TaskQueue(Protocol):
    async def enqueue(
        self, name: str, args: Mapping[str, str], *, job_id: str | None = None
    ) -> bool:
        """Queue a task. Returns ``False`` when ``job_id`` is already queued or running.

        Raises ``qumind.core.errors.QueueUnavailable`` when the backend cannot take it.
        """
        ...


class InMemoryTaskQueue:
    """FIFO queue with the same ``job_id`` rule as the production queue. Not for production."""

    def __init__(self) -> None:
        self._queued: deque[Task] = deque()
        self._active_ids: set[str] = set()

    @property
    def pending(self) -> tuple[Task, ...]:
        return tuple(self._queued)

    async def enqueue(
        self, name: str, args: Mapping[str, str], *, job_id: str | None = None
    ) -> bool:
        if job_id is not None:
            if job_id in self._active_ids:
                return False
            self._active_ids.add(job_id)
        self._queued.append(Task(name=name, args=dict(args), job_id=job_id))
        return True

    def take(self) -> Task | None:
        """Start the oldest queued task; its ``job_id`` stays held until ``complete``."""
        return self._queued.popleft() if self._queued else None

    def complete(self, task: Task) -> None:
        """Finish a taken task (success or failure) and release its ``job_id``."""
        if task.job_id is not None:
            self._active_ids.discard(task.job_id)
