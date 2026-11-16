"""Collection and document upsert/delete semantics (spec §6.4, D16, D18, D19).

Inline content is written through the ``FileStore`` as an immutable ``document_file`` object
(D25) and becomes the single current source (D26). Write order: fence, collection lookup, lock or
insert the document row, plan the outcome, write the object, supersede the old source and insert
the new one; the caller commits. A failure before commit leaves an unreferenced object that goes
with its prefix (no compensating delete).

Every write method runs inside a unit of work supplied by the caller, and takes the D17 write
fence as its first database statement. Indexing and file cleanup are queued by the caller
after commit (``should_index``, the returned ``StorageDeletionRead``); nothing here enqueues.
"""

import uuid
from collections.abc import Callable
from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.documents.cleanup import (
    CLEANUP_RETRY_BASE_S,
    CLEANUP_RETRY_MAX_S,
    CleanupOutcome,
    StoredFileCleanup,
    cleanup_backoff,
)
from qumind.core.documents.errors import (
    CollectionNotFound,
    DocumentNotFound,
    DocumentTooLarge,
    EmptyFile,
    FileTooLarge,
)
from qumind.core.documents.hashing import hash_bytes, hash_text
from qumind.core.documents.models import (
    Collection,
    Document,
    DocumentFile,
    DocumentFileOrigin,
    DocumentStatus,
)
from qumind.core.documents.planning import plan_upsert
from qumind.core.documents.protocols import (
    CollectionStore,
    DocumentFileStore,
    DocumentStore,
    StorageDeletionStore,
    WriteFence,
)
from qumind.core.documents.repo import (
    CollectionRepo,
    DocumentFileRepo,
    DocumentRepo,
    StorageDeletionRepo,
)
from qumind.core.documents.schemas import (
    CollectionRead,
    CollectionUpsert,
    DocumentOutcome,
    DocumentRead,
    DocumentUpsert,
    DocumentUpsertResult,
    StorageDeletionRead,
)
from qumind.core.documents.storage import FileStore, storage_key, storage_prefix
from qumind.core.tenancy.service import acquire_write_fence

__all__ = [
    "CLEANUP_RETRY_BASE_S",
    "CLEANUP_RETRY_MAX_S",
    "CleanupOutcome",
    "DocumentService",
    "cleanup_backoff",
]

INSERT_ATTEMPTS = 2


class DocumentService:
    def __init__(
        self,
        *,
        max_document_bytes: int,
        max_file_bytes: int,
        collections: CollectionStore | None = None,
        documents: DocumentStore | None = None,
        files: DocumentFileStore | None = None,
        file_store: FileStore,
        deletions: StorageDeletionStore | None = None,
        fence: WriteFence = acquire_write_fence,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._max_document_bytes = max_document_bytes
        self._max_file_bytes = max_file_bytes
        self._collections: CollectionStore = collections or CollectionRepo()
        self._documents: DocumentStore = documents or DocumentRepo()
        self._files: DocumentFileStore = files or DocumentFileRepo()
        self._file_store = file_store
        self._deletions: StorageDeletionStore = deletions or StorageDeletionRepo()
        self._fence = fence
        self._cleanup = StoredFileCleanup(
            file_store=file_store, deletions=self._deletions, clock=clock
        )

    async def upsert_collection(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        collection_key: str,
        data: CollectionUpsert,
    ) -> CollectionRead:
        await self._fence(session, namespace_id)
        row = await self._collections.upsert(
            session,
            namespace_id,
            collection_key,
            title=data.title,
            clear_title=data.clears_title,
            metadata=data.metadata,
        )
        return CollectionRead.from_row(row)

    async def upsert_document(
        self,
        session: AsyncSession,
        client_app_id: uuid.UUID,
        namespace_id: uuid.UUID,
        collection_key: str,
        document_key: str,
        data: DocumentUpsert,
    ) -> DocumentUpsertResult:
        new_hash = self._hash_within_limit(data.content)
        await self._fence(session, namespace_id)
        collection = await self._require_collection(session, namespace_id, collection_key)

        for _ in range(INSERT_ATTEMPTS):
            existing = await self._documents.get_by_key(
                session, namespace_id, collection.id, document_key, for_update=True
            )
            if existing is not None:
                return await self._update(
                    session, client_app_id, namespace_id, existing, data, new_hash
                )
            created = await self._documents.insert_if_absent(
                session,
                namespace_id,
                collection.id,
                document_key,
                path=[s.model_dump() for s in data.path or []],
                title=data.title,
                metadata=dict(data.metadata or {}),
                content_hash=new_hash,
                source_updated_at=data.source_updated_at,
            )
            if created is not None:
                if new_hash is not None and data.content is not None:
                    await self._replace_source(
                        session,
                        client_app_id,
                        namespace_id,
                        created,
                        data=data.content.encode("utf-8"),
                        content_hash=new_hash,
                        mime_type=data.content_type,
                        origin=DocumentFileOrigin.INLINE,
                    )
                return self._result(created, DocumentOutcome.CREATED, should_index=bool(new_hash))
            # A concurrent writer created it between our read and insert: re-read and update.
        msg = "document upsert lost the insert race twice"
        raise RuntimeError(msg)

    async def attach_file(
        self,
        session: AsyncSession,
        client_app_id: uuid.UUID,
        namespace_id: uuid.UUID,
        collection_key: str,
        document_key: str,
        *,
        data: bytes,
        mime_type: str,
    ) -> DocumentUpsertResult:
        """Make an uploaded file the document's current content source (spec §6.4 rule 5).

        The caller has already checked ``mime_type`` against the parser allow-list. Same write
        order as inline content: fence, collection, document row lock, plan, object write,
        supersede, insert. A hash equal to the current source's writes nothing (``unchanged``, or
        ``reindex_queued`` when the document still needs indexing, D16). Replaced files are kept
        (D21). The document must already exist (``PUT`` it without content first).
        """
        if not data:
            raise EmptyFile
        if len(data) > self._max_file_bytes:
            raise FileTooLarge
        new_hash = hash_bytes(data)
        await self._fence(session, namespace_id)
        collection = await self._require_collection(session, namespace_id, collection_key)
        existing = await self._documents.get_by_key(
            session, namespace_id, collection.id, document_key, for_update=True
        )
        if existing is None:
            raise DocumentNotFound
        plan = plan_upsert(existing, DocumentUpsert(), new_hash)
        if plan.outcome is DocumentOutcome.CONTENT_CHANGED:
            await self._replace_source(
                session,
                client_app_id,
                namespace_id,
                existing,
                data=data,
                content_hash=new_hash,
                mime_type=mime_type,
                origin=DocumentFileOrigin.UPLOAD,
            )
        updated = existing
        if not plan.changes.is_empty:
            applied = await self._documents.apply_changes(
                session, namespace_id, existing.id, plan.changes
            )
            if applied is None:
                raise DocumentNotFound
            updated = applied
        should_index = plan.outcome in (
            DocumentOutcome.CONTENT_CHANGED,
            DocumentOutcome.REINDEX_QUEUED,
        )
        return self._result(updated, plan.outcome, should_index=should_index)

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
        doc = await self._documents.get_by_key(
            session, namespace_id, collection.id, document_key, for_update=True
        )
        if doc is None:
            raise DocumentNotFound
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

    async def get_document(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        collection_key: str,
        document_key: str,
    ) -> DocumentRead:
        collection = await self._require_collection(session, namespace_id, collection_key)
        doc = await self._documents.get_by_key(session, namespace_id, collection.id, document_key)
        if doc is None:
            raise DocumentNotFound
        return DocumentRead.from_row(doc)

    async def _replace_source(
        self,
        session: AsyncSession,
        client_app_id: uuid.UUID,
        namespace_id: uuid.UUID,
        document: Document,
        *,
        data: bytes,
        content_hash: str,
        mime_type: str,
        origin: DocumentFileOrigin,
    ) -> DocumentFile:
        """Write a new immutable object, supersede the current source, insert the new one (D25).

        Shared by inline ``PUT`` and uploads. The object is written before the rows; if
        the commit later fails the object is unreferenced and goes with its prefix.
        """
        file_id = uuid.uuid4()
        key = storage_key(client_app_id, namespace_id, document.collection_id, document.id, file_id)
        await self._file_store.put(key, data)
        await self._files.supersede_current(session, namespace_id, document.id)
        return await self._files.insert(
            session,
            namespace_id,
            document.id,
            file_id=file_id,
            origin=origin,
            storage_key=key,
            mime_type=mime_type,
            size_bytes=len(data),
            content_hash=content_hash,
        )

    async def _update(
        self,
        session: AsyncSession,
        client_app_id: uuid.UUID,
        namespace_id: uuid.UUID,
        existing: Document,
        data: DocumentUpsert,
        new_hash: str | None,
    ) -> DocumentUpsertResult:
        plan = plan_upsert(existing, data, new_hash)
        if (
            plan.outcome is DocumentOutcome.CONTENT_CHANGED
            and data.content is not None
            and new_hash is not None
        ):
            await self._replace_source(
                session,
                client_app_id,
                namespace_id,
                existing,
                data=data.content.encode("utf-8"),
                content_hash=new_hash,
                mime_type=data.content_type,
                origin=DocumentFileOrigin.INLINE,
            )
        row = existing
        if not plan.changes.is_empty:
            updated = await self._documents.apply_changes(
                session, namespace_id, existing.id, plan.changes
            )
            if updated is None:
                raise DocumentNotFound
            row = updated
        should_index = plan.outcome in (
            DocumentOutcome.CONTENT_CHANGED,
            DocumentOutcome.REINDEX_QUEUED,
        )
        return self._result(row, plan.outcome, should_index=should_index)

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

    def _hash_within_limit(self, content: str | None) -> str | None:
        if content is None:
            return None
        if len(content.encode("utf-8")) > self._max_document_bytes:
            raise DocumentTooLarge
        return hash_text(content)

    @staticmethod
    def _result(
        row: Document, outcome: DocumentOutcome, *, should_index: bool
    ) -> DocumentUpsertResult:
        return DocumentUpsertResult(
            document_id=row.id,
            collection_id=row.collection_id,
            document_key=row.external_key,
            status=DocumentStatus(row.status),
            outcome=outcome,
            should_index=should_index,
            content_hash=row.content_hash,
        )
