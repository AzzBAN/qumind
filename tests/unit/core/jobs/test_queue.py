"""``InMemoryTaskQueue`` and the index job-id helper (spec D28)."""

import uuid

from qumind.core.ingestion.tasks import index_job_id
from qumind.core.jobs.queue import InMemoryTaskQueue

DOC = uuid.UUID("22222222-2222-2222-2222-222222222222")


def test_index_job_id_is_document_id_and_content_hash() -> None:
    assert index_job_id(DOC, "abc") == f"index:{DOC}:abc"


def test_index_job_id_differs_per_content_hash() -> None:
    assert index_job_id(DOC, "abc") != index_job_id(DOC, "abd")


async def test_in_memory_queue_drops_duplicate_job_id_while_pending() -> None:
    queue = InMemoryTaskQueue()

    first = await queue.enqueue("index_document", {"k": "v"}, job_id="j1")
    second = await queue.enqueue("index_document", {"k": "v"}, job_id="j1")

    assert (first, second) == (True, False)
    assert len(queue.pending) == 1


async def test_in_memory_queue_drops_duplicate_job_id_while_running() -> None:
    queue = InMemoryTaskQueue()
    await queue.enqueue("index_document", {}, job_id="j1")
    running = queue.take()
    assert running is not None

    accepted = await queue.enqueue("index_document", {}, job_id="j1")

    assert accepted is False
    assert queue.pending == ()


async def test_in_memory_queue_accepts_job_id_again_after_completion() -> None:
    queue = InMemoryTaskQueue()
    await queue.enqueue("index_document", {}, job_id="j1")
    task = queue.take()
    assert task is not None
    queue.complete(task)

    accepted = await queue.enqueue("index_document", {}, job_id="j1")

    assert accepted is True


async def test_in_memory_queue_without_job_id_never_dedups() -> None:
    queue = InMemoryTaskQueue()

    results = [await queue.enqueue("t", {}), await queue.enqueue("t", {})]

    assert results == [True, True]
    assert len(queue.pending) == 2


async def test_in_memory_queue_take_is_fifo_and_empty_returns_none() -> None:
    queue = InMemoryTaskQueue()
    await queue.enqueue("a", {})
    await queue.enqueue("b", {})

    names = [t.name for t in (queue.take(), queue.take()) if t is not None]

    assert names == ["a", "b"]
    assert queue.take() is None
