"""Queue task of the namespace purge: name, deterministic queue ID, arguments (D28, D15).

The purge message carries ``client_app_id`` too: the delete phase and the final namespace-row
delete filter by it as well as by ``namespace_id``.
"""

import uuid
from collections.abc import Mapping
from typing import Protocol

PURGE_NAMESPACE_TASK = "purge_namespace"


class PurgeEnqueuer(Protocol):
    """Satisfied by ``core.jobs.queue.TaskQueue``."""

    async def enqueue(
        self, name: str, args: Mapping[str, str], *, job_id: str | None = None
    ) -> bool: ...


def purge_job_id(namespace_id: uuid.UUID) -> str:
    """One queue ID per namespace, so repeated enqueues (API, resume scan) coalesce."""
    return f"purge:{namespace_id}"


def purge_args(client_app_id: uuid.UUID, namespace_id: uuid.UUID) -> Mapping[str, str]:
    return {"client_app_id": str(client_app_id), "namespace_id": str(namespace_id)}
