"""Queue tasks of the ingestion module: names, deterministic job IDs, arguments (D28, D29)."""

import uuid
from collections.abc import Mapping
from typing import Protocol

from qumind.core.errors import QueueUnavailable
from qumind.core.observability import get_logger

INDEX_DOCUMENT_TASK = "index_document"
FETCH_FILE_TASK = "fetch_file"

log = get_logger("qumind.documents")


class TaskEnqueuer(Protocol):
    """Satisfied by ``core.jobs.queue.TaskQueue``."""

    async def enqueue(
        self, name: str, args: Mapping[str, str], *, job_id: str | None = None
    ) -> bool: ...


def index_job_id(document_id: uuid.UUID, content_hash: str) -> str:
    """Queue job ID of one document version, so repeats coalesce into one run (D28)."""
    return f"index:{document_id}:{content_hash}"


def index_task_args(
    namespace_id: uuid.UUID, document_id: uuid.UUID, expected_hash: str
) -> Mapping[str, str]:
    return {
        "namespace_id": str(namespace_id),
        "document_id": str(document_id),
        "expected_hash": expected_hash,
    }


def fetch_job_id(file_id: uuid.UUID) -> str:
    """Queue job ID of one fetch, so repeated requests coalesce into one download (D29)."""
    return f"fetch:{file_id}"


def fetch_task_args(namespace_id: uuid.UUID, file_id: uuid.UUID) -> Mapping[str, str]:
    return {"namespace_id": str(namespace_id), "file_id": str(file_id)}


async def enqueue_after_commit(
    queue: TaskEnqueuer, name: str, args: Mapping[str, str], *, job_id: str | None = None
) -> None:
    """Enqueue work for data that is already committed. A failed enqueue is logged, not raised:
    the sweeper re-enqueues pending documents, fetches, and due outbox rows.
    """
    try:
        await queue.enqueue(name, args, job_id=job_id)
    except QueueUnavailable:
        log.warning("enqueue_failed", task=name, job_id=job_id)
