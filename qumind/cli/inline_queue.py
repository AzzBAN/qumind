"""In-process task queue for the local harness (plan P1-46).

``InlineQueue`` is a ``TaskEnqueuer`` that holds tasks until ``drain`` runs them through the
worker's ``TaskHandlers``, so ``qumind-cli`` indexes and runs jobs without Redis or a worker
process. It applies the same ``job_id`` rule as the production queue (an ID that is queued is
not queued twice). Retries run at once, with no delay, up to ``max_attempts``. Webhook and
purge tasks are not run by the harness; they are counted as skipped.
"""

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from qumind.core.documents.tasks import DELETE_STORED_FILES_TASK
from qumind.core.ingestion.tasks import FETCH_FILE_TASK, INDEX_DOCUMENT_TASK
from qumind.core.jobs.tasks import RUN_JOB_TASK, RetryTask
from qumind.core.observability import get_logger

__all__ = ["DrainReport", "InlineHandlers", "InlineQueue"]

_log = get_logger(__name__)


class InlineHandlers(Protocol):
    """The subset of ``TaskHandlers`` the harness runs."""

    async def index_document(self, args: Mapping[str, str], *, attempt: int) -> None: ...
    async def fetch_file(self, args: Mapping[str, str], *, attempt: int) -> None: ...
    async def delete_stored_files(self, args: Mapping[str, str]) -> None: ...
    async def run_job(self, args: Mapping[str, str]) -> None: ...


@dataclass(frozen=True, slots=True)
class DrainReport:
    ran: int
    failed: tuple[str, ...]  # task names whose handler raised
    skipped: tuple[str, ...]  # task names the harness does not run


@dataclass(frozen=True, slots=True)
class _Queued:
    name: str
    args: Mapping[str, str]
    job_id: str | None


class InlineQueue:
    def __init__(self, *, max_attempts: int) -> None:
        if max_attempts < 1:
            msg = f"max_attempts must be positive, got {max_attempts}"
            raise ValueError(msg)
        self._max_attempts = max_attempts
        self._queued: deque[_Queued] = deque()
        self._active_ids: set[str] = set()

    async def enqueue(
        self, name: str, args: Mapping[str, str], *, job_id: str | None = None
    ) -> bool:
        if job_id is not None:
            if job_id in self._active_ids:
                return False
            self._active_ids.add(job_id)
        self._queued.append(_Queued(name, dict(args), job_id))
        return True

    async def drain(self, handlers: InlineHandlers) -> DrainReport:
        """Run queued tasks, including ones they enqueue, until the queue is empty."""
        ran = 0
        failed: list[str] = []
        skipped: list[str] = []
        while self._queued:
            task = self._queued.popleft()
            try:
                if await self._run(handlers, task):
                    ran += 1
                else:
                    skipped.append(task.name)
            except Exception as error:  # one failed task must not stop the drain
                failed.append(task.name)
                _log.error("inline_task_failed", task=task.name, error_type=type(error).__name__)
            finally:
                if task.job_id is not None:
                    self._active_ids.discard(task.job_id)
        return DrainReport(ran=ran, failed=tuple(failed), skipped=tuple(skipped))

    async def _run(self, handlers: InlineHandlers, task: _Queued) -> bool:
        for attempt in range(1, self._max_attempts + 1):
            try:
                return await _dispatch(handlers, task, attempt)
            except RetryTask:
                continue
        msg = f"{task.name} still retrying after {self._max_attempts} attempts"
        raise RuntimeError(msg)


async def _dispatch(handlers: InlineHandlers, task: _Queued, attempt: int) -> bool:
    """Run one task; ``False`` when the harness does not run this kind of task."""
    if task.name == INDEX_DOCUMENT_TASK:
        await handlers.index_document(task.args, attempt=attempt)
    elif task.name == FETCH_FILE_TASK:
        await handlers.fetch_file(task.args, attempt=attempt)
    elif task.name == DELETE_STORED_FILES_TASK:
        await handlers.delete_stored_files(task.args)
    elif task.name == RUN_JOB_TASK:
        await handlers.run_job(task.args)
    else:
        return False
    return True
