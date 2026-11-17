"""Queue task for removing a deleted document's or collection's stored files (D18)."""

import uuid
from collections.abc import Mapping

DELETE_STORED_FILES_TASK = "delete_stored_files"


def delete_files_job_id(storage_deletion_id: uuid.UUID) -> str:
    """Deterministic queue ID, so the producer's and the sweeper's enqueues deduplicate (D28)."""
    return f"delete_files:{storage_deletion_id}"


def delete_files_task_args(
    namespace_id: uuid.UUID, storage_deletion_id: uuid.UUID
) -> Mapping[str, str]:
    return {"namespace_id": str(namespace_id), "storage_deletion_id": str(storage_deletion_id)}
