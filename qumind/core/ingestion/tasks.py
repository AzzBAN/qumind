"""Queue task for indexing one document version: name, deterministic job ID, arguments (D28)."""

import uuid
from collections.abc import Mapping

INDEX_DOCUMENT_TASK = "index_document"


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
