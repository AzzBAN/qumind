"""Job submission use case: persist, then queue the run after commit (plan P1-40, P1-41).

``JobService.submit`` only persists a ``queued`` job. A repeat of an identical request
(``is_duplicate``) returns the original job and queues nothing; a new job is queued by its
deterministic ID. A failed enqueue is logged, not raised: the job is committed and the
sweeper re-enqueues jobs left ``queued``.
"""

from collections.abc import Mapping
from typing import Any, Protocol

from qumind.core.ingestion.tasks import TaskEnqueuer
from qumind.core.jobs.schemas import SubmitResult
from qumind.core.jobs.tasks import enqueue_run_job
from qumind.core.tenancy.schemas import NamespaceRead

__all__ = ["JobCommands"]


class JobSubmitting(Protocol):
    async def submit(
        self,
        namespace: NamespaceRead,
        *,
        pipeline: str,
        idempotency_key: str,
        job_input: Mapping[str, Any],
    ) -> SubmitResult: ...


class JobCommands:
    def __init__(self, service: JobSubmitting, queue: TaskEnqueuer) -> None:
        self._service = service
        self._queue = queue

    async def submit(
        self,
        namespace: NamespaceRead,
        *,
        pipeline: str,
        idempotency_key: str,
        job_input: Mapping[str, Any],
    ) -> SubmitResult:
        result = await self._service.submit(
            namespace, pipeline=pipeline, idempotency_key=idempotency_key, job_input=job_input
        )
        if not result.is_duplicate:
            await enqueue_run_job(self._queue, namespace.id, result.job.id)
        return result
