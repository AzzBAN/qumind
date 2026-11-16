"""Stored-file cleanup step of the D18 outbox (spec D18).

Deletes every file under an outbox row's storage prefix, then the row. Idempotent, and a failed
delete is recorded for a later retry rather than raised.
"""

import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from enum import StrEnum

from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.documents.protocols import StorageDeletionStore
from qumind.core.documents.repo import StorageDeletionRepo
from qumind.core.documents.storage import FileStore
from qumind.core.errors import QumindError
from qumind.core.observability import get_logger

CLEANUP_RETRY_BASE_S = 30
CLEANUP_RETRY_MAX_S = 3600
_MAX_BACKOFF_DOUBLINGS = 16  # keeps the shift small; the cap applies long before this

log = get_logger("qumind.documents")


class CleanupOutcome(StrEnum):
    DELETED = "deleted"  # files removed, outbox row removed
    ALREADY_DONE = "already_done"  # the row is gone (another run finished it)
    RETRY_LATER = "retry_later"  # the delete failed; the row stays, due again later


def cleanup_backoff(attempts: int) -> timedelta:
    """Delay before the next cleanup attempt, after ``attempts`` failures (1 = first failure)."""
    doublings = min(max(attempts - 1, 0), _MAX_BACKOFF_DOUBLINGS)
    return timedelta(seconds=min(CLEANUP_RETRY_BASE_S * 2**doublings, CLEANUP_RETRY_MAX_S))


class StoredFileCleanup:
    def __init__(
        self,
        *,
        file_store: FileStore,
        deletions: StorageDeletionStore | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._file_store = file_store
        self._deletions: StorageDeletionStore = deletions or StorageDeletionRepo()
        self._clock = clock

    async def delete_stored_files(
        self, session: AsyncSession, namespace_id: uuid.UUID, deletion_id: uuid.UUID
    ) -> CleanupOutcome:
        """D18 cleanup step: delete every file under the outbox row's prefix, then the row.

        Idempotent: a missing row is done, and deleting an absent prefix is a no-op. A failed
        delete is not raised: it bumps ``attempts``, records a client-safe error type, and
        pushes ``next_attempt_at`` out, so the caller commits and a sweeper retries later.
        """
        # No write fence on purpose: this only deletes files under a unique, immutable UUID
        # prefix and its own outbox row, and never inserts. A purge that wins the race leaves
        # the row missing, which is ALREADY_DONE.
        row = await self._deletions.get(session, namespace_id, deletion_id)
        if row is None:
            return CleanupOutcome.ALREADY_DONE
        try:
            await self._file_store.delete_prefix(row.storage_prefix)
        except (OSError, QumindError) as e:
            retry_at = self._clock() + cleanup_backoff(row.attempts + 1)
            await self._deletions.record_failure(
                session,
                namespace_id,
                deletion_id,
                error=type(e).__name__,
                next_attempt_at=retry_at,
            )
            log.warning(
                "stored_file_cleanup_failed",
                namespace_id=str(namespace_id),
                deletion_id=str(deletion_id),
                error_type=type(e).__name__,
            )
            return CleanupOutcome.RETRY_LATER
        await self._deletions.delete(session, namespace_id, deletion_id)
        return CleanupOutcome.DELETED
