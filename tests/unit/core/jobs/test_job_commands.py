"""``JobCommands``: a new job is queued by its deterministic ID after commit; a repeat is not."""

import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, cast

from qumind.core.errors import QueueUnavailable
from qumind.core.jobs.commands import JobCommands
from qumind.core.jobs.models import JobStatus
from qumind.core.jobs.queue import InMemoryTaskQueue
from qumind.core.jobs.schemas import JobRead, SubmitResult
from qumind.core.jobs.tasks import RUN_JOB_TASK, run_job_queue_id
from qumind.core.tenancy.schemas import NamespaceRead

NS_ID = uuid.uuid4()
NAMESPACE = cast(NamespaceRead, type("N", (), {"id": NS_ID})())


def _job() -> JobRead:
    now = datetime.now(UTC)
    return JobRead(
        id=uuid.uuid4(),
        namespace_id=NS_ID,
        pipeline="echo",
        idempotency_key="k",
        status=JobStatus.QUEUED,
        input={},
        attempts=0,
        created_at=now,
        updated_at=now,
    )


class Service:
    def __init__(self, *, duplicate: bool) -> None:
        self.job = _job()
        self.duplicate = duplicate

    async def submit(
        self,
        namespace: NamespaceRead,
        *,
        pipeline: str,
        idempotency_key: str,
        job_input: Mapping[str, Any],
    ) -> SubmitResult:
        return SubmitResult(self.job, is_duplicate=self.duplicate)


async def _submit(commands: JobCommands) -> SubmitResult:
    return await commands.submit(NAMESPACE, pipeline="echo", idempotency_key="k", job_input={})


async def test_new_job_is_enqueued_with_a_deterministic_id() -> None:
    queue, service = InMemoryTaskQueue(), Service(duplicate=False)

    await _submit(JobCommands(service, queue))

    (task,) = queue.pending
    assert task.name == RUN_JOB_TASK
    assert task.job_id == run_job_queue_id(service.job.id)
    assert task.args == {"namespace_id": str(NS_ID), "job_id": str(service.job.id)}


async def test_duplicate_submission_enqueues_nothing() -> None:
    queue = InMemoryTaskQueue()

    result = await _submit(JobCommands(Service(duplicate=True), queue))

    assert result.is_duplicate
    assert queue.pending == ()


async def test_failed_enqueue_is_logged_not_raised() -> None:
    class Down:
        async def enqueue(
            self, name: str, args: Mapping[str, str], *, job_id: str | None = None
        ) -> bool:
            raise QueueUnavailable

    result = await _submit(JobCommands(Service(duplicate=False), Down()))

    assert not result.is_duplicate
