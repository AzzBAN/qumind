"""Document and collection deletion with the D18 storage-deletion outbox.

A delete removes the rows and writes exactly one ``storage_deletion`` outbox row for the
object prefix, all in the caller's transaction (after the D17 write fence). The caller enqueues
the cleanup task after commit; ``delete_stored_files`` is that task's body.
"""

import uuid
from collections.abc import Callable
from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.documents.cleanup import CleanupOutcome, StoredFileCleanup
from qumind.core.documents.errors import CollectionNotFound, DocumentNotFound
from qumind.core.documents.models import Collection
from qumind.core.documents.protocols import (
    CollectionStore,
    DocumentStore,
    StorageDeletionStore,
    TopicDetacher,
    WriteFence,
)
from qumind.core.documents.repo import CollectionRepo, DocumentRepo, StorageDeletionRepo
from qumind.core.documents.schemas import StorageDeletionRead
from qumind.core.documents.storage import FileStore, storage_prefix
from qumind.core.tenancy.service import acquire_write_fence

__all__ = ["DocumentDeletion"]


class DocumentDeletion:
    def __init__(
        self,
        *,
        file_store: FileStore,
        topics: TopicDetacher,
        collections: CollectionStore | None = None,
        documents: DocumentStore | None = None,
        deletions: StorageDeletionStore | None = None,
        fence: WriteFence = acquire_write_fence,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._collections: CollectionStore = collections or CollectionRepo()
        self._documents: DocumentStore = documents or DocumentRepo()
        self._deletions: StorageDeletionStore = deletions or StorageDeletionRepo()
        self._topics = topics
        self._fence = fence
        self._cleanup = StoredFileCleanup(
            file_store=file_store, deletions=self._deletions, clock=clock
        )

    async def delete_stored_files(
        self, session: AsyncSession, namespace_id: uuid.UUID, deletion_id: uuid.UUID
    ) -> CleanupOutcome:
        """D18 cleanup step; see ``StoredFileCleanup.delete_stored_files``."""
        return await self._cleanup.delete_stored_files(session, namespace_id, deletion_id)

    async def delete_document(
        self,
        session: AsyncSession,
        client_app_id: uuid.UUID,
        namespace_id: uuid.UUID,
        collection_key: str,
        document_key: str,
    ) -> StorageDeletionRead:
        """Hard delete plus exactly one outbox row for the document's prefix (D18)."""
        await self._fence(session, namespace_id)
        collection = await self._require_collection(session, namespace_id, collection_key)
        doc = await self._documents.get_by_key(session, namespace_id, collection.id, document_key)
        if doc is None:
            raise DocumentNotFound
        # Same order as the indexing swap: document lock, then (inside detach) collection lock.
        await self._documents.acquire_indexing_lock(session, namespace_id, doc.id)
        await self._topics.detach_document(
            session, namespace_id, collection_id=collection.id, document_id=doc.id
        )
        if not await self._documents.delete(session, namespace_id, doc.id):
            raise DocumentNotFound
        prefix = storage_prefix(client_app_id, namespace_id, collection.id, doc.id)
        return await self._enqueue_deletion(session, namespace_id, prefix)

    async def delete_collection(
        self,
        session: AsyncSession,
        client_app_id: uuid.UUID,
        namespace_id: uuid.UUID,
        collection_key: str,
    ) -> StorageDeletionRead:
        """Hard delete (documents cascade) plus one outbox row for the collection prefix."""
        await self._fence(session, namespace_id)
        collection = await self._require_collection(session, namespace_id, collection_key)
        if not await self._collections.delete(session, namespace_id, collection.id):
            raise CollectionNotFound
        prefix = storage_prefix(client_app_id, namespace_id, collection.id)
        return await self._enqueue_deletion(session, namespace_id, prefix)

    async def _require_collection(
        self, session: AsyncSession, namespace_id: uuid.UUID, collection_key: str
    ) -> Collection:
        collection = await self._collections.get_by_key(session, namespace_id, collection_key)
        if collection is None:
            raise CollectionNotFound
        return collection

    async def _enqueue_deletion(
        self, session: AsyncSession, namespace_id: uuid.UUID, prefix: str
    ) -> StorageDeletionRead:
        row = await self._deletions.insert(session, namespace_id, prefix)
        return StorageDeletionRead.from_row(row)
