"""``Sweeper`` over fakes: queue IDs shared with producers, injected repos (R4, R6)."""

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta
from types import SimpleNamespace
from typing import Any, cast

from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.config import SweepSettings
from qumind.core.db.rls import RlsContext
from qumind.core.documents.tasks import DELETE_STORED_FILES_TASK, delete_files_job_id
from qumind.core.ingestion.tasks import INDEX_DOCUMENT_TASK, index_job_id
from qumind.core.jobs.queue import InMemoryTaskQueue
from qumind.core.jobs.sweeper import Sweeper, SweepItem

NS = uuid.uuid4()


class FakeScan:
    def __init__(self, *, deletions: list[SweepItem], pending: list[SweepItem]) -> None:
        self._deletions = deletions
        self._pending = pending

    async def due_storage_deletions(self, limit: int) -> list[SweepItem]:
        return self._deletions

    async def stale_pending_documents(
        self, older_than: timedelta, expire_after: timedelta, limit: int
    ) -> list[SweepItem]:
        return self._pending

    async def expired_pending_fetches(self, expire_after: timedelta, limit: int) -> list[SweepItem]:
        return []

    async def stale_queued_jobs(
        self, queued_older_than: timedelta, running_older_than: timedelta, limit: int
    ) -> list[SweepItem]:
        return []

    async def due_webhook_deliveries(self, limit: int) -> list[SweepItem]:
        return []


class FakeDb:
    @asynccontextmanager
    async def unit_of_work(self, context: RlsContext) -> AsyncIterator[AsyncSession]:
        yield cast(AsyncSession, object())


class FakeDocuments:
    def __init__(self, content_hash: str) -> None:
        self.hash = content_hash
        self.reads = 0

    async def get_by_id(self, session: Any, namespace_id: uuid.UUID, document_id: uuid.UUID) -> Any:
        self.reads += 1
        return SimpleNamespace(content_hash=self.hash)


class FakeFiles:
    async def get_current(
        self, session: Any, namespace_id: uuid.UUID, document_id: uuid.UUID
    ) -> Any:
        raise AssertionError("not reached: the document already has a content hash")


def _sweeper(
    queue: InMemoryTaskQueue,
    scan: FakeScan,
    *,
    documents: FakeDocuments | None = None,
) -> Sweeper:
    return Sweeper(
        scan=cast(Any, scan),
        db=FakeDb(),
        queue=queue,
        fetches=cast(Any, None),
        settings=SweepSettings(),
        documents=cast(Any, documents),
        files=cast(Any, FakeFiles()),
    )


async def test_sweeper_requeues_deletion_under_the_producers_job_id() -> None:
    queue = InMemoryTaskQueue()
    item = SweepItem(id=uuid.uuid4(), namespace_id=NS)
    sweeper = _sweeper(queue, FakeScan(deletions=[item], pending=[]))

    report = await sweeper.sweep()

    (task,) = queue.pending
    assert report.storage_deletions == 1
    assert (task.name, task.job_id) == (DELETE_STORED_FILES_TASK, delete_files_job_id(item.id))


async def test_sweeper_deletion_enqueue_is_dropped_when_the_producer_already_queued_it() -> None:
    queue = InMemoryTaskQueue()
    item = SweepItem(id=uuid.uuid4(), namespace_id=NS)
    await queue.enqueue(DELETE_STORED_FILES_TASK, {}, job_id=delete_files_job_id(item.id))
    sweeper = _sweeper(queue, FakeScan(deletions=[item], pending=[]))

    report = await sweeper.sweep()

    assert report.storage_deletions == 0
    assert len(queue.pending) == 1


async def test_sweeper_reads_pending_documents_through_the_injected_repos() -> None:
    queue = InMemoryTaskQueue()
    item = SweepItem(id=uuid.uuid4(), namespace_id=NS)
    documents = FakeDocuments("hash-1")
    sweeper = _sweeper(queue, FakeScan(deletions=[], pending=[item]), documents=documents)

    await sweeper.sweep()

    (task,) = queue.pending
    assert documents.reads == 1
    assert (task.name, task.job_id) == (INDEX_DOCUMENT_TASK, index_job_id(item.id, "hash-1"))


class FakeResumer:
    def __init__(self) -> None:
        self.calls = 0

    async def resume_purges(self) -> int:
        self.calls += 1
        return 2


async def test_sweeper_resumes_purges_and_reports_the_count() -> None:
    resumer = FakeResumer()
    sweeper = Sweeper(
        scan=cast(Any, FakeScan(deletions=[], pending=[])),
        db=FakeDb(),
        queue=InMemoryTaskQueue(),
        fetches=cast(Any, None),
        settings=SweepSettings(),
        purges=resumer,
    )

    report = await sweeper.sweep()

    assert (resumer.calls, report.purges_resumed) == (1, 2)


async def test_sweeper_without_a_resumer_reports_no_resumed_purges() -> None:
    sweeper = _sweeper(InMemoryTaskQueue(), FakeScan(deletions=[], pending=[]))

    report = await sweeper.sweep()

    assert report.purges_resumed == 0
