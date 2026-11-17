"""The file-deletion task has one deterministic queue ID, shared by producer and sweeper (R4)."""

import uuid
from datetime import UTC, datetime
from typing import Any, cast

from qumind.core.documents.schemas import StorageDeletionRead
from qumind.core.documents.tasks import DELETE_STORED_FILES_TASK, delete_files_job_id
from qumind.core.ingestion.commands import DocumentCommands
from qumind.core.jobs.queue import InMemoryTaskQueue

NS = uuid.uuid4()


def _deletion() -> StorageDeletionRead:
    return StorageDeletionRead(
        id=uuid.uuid4(),
        namespace_id=NS,
        storage_prefix="app/ns/coll/doc",
        attempts=0,
        next_attempt_at=datetime(2026, 1, 1, tzinfo=UTC),
        last_error=None,
    )


def test_delete_files_job_id_is_stable_per_deletion() -> None:
    deletion_id = uuid.uuid4()

    assert delete_files_job_id(deletion_id) == delete_files_job_id(deletion_id)
    assert delete_files_job_id(deletion_id) != delete_files_job_id(uuid.uuid4())


async def test_double_cleanup_enqueue_is_deduplicated() -> None:
    queue = InMemoryTaskQueue()
    commands = DocumentCommands(cast(Any, None), cast(Any, None), queue, deletion=cast(Any, None))
    deletion = _deletion()

    await commands._enqueue_cleanup(deletion)
    await commands._enqueue_cleanup(deletion)

    (task,) = queue.pending
    assert task.name == DELETE_STORED_FILES_TASK
    assert task.job_id == delete_files_job_id(deletion.id)


async def test_a_sweeper_enqueue_after_the_producer_is_deduplicated() -> None:
    queue = InMemoryTaskQueue()
    commands = DocumentCommands(cast(Any, None), cast(Any, None), queue, deletion=cast(Any, None))
    deletion = _deletion()
    await commands._enqueue_cleanup(deletion)

    accepted = await queue.enqueue(
        DELETE_STORED_FILES_TASK, {}, job_id=delete_files_job_id(deletion.id)
    )

    assert accepted is False
