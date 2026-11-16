"""In-memory stores implementing the service's repo Protocols (no DB, no mocks)."""

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.documents.models import (
    Collection,
    Document,
    DocumentFile,
    DocumentFileOrigin,
    DocumentFileStatus,
    DocumentStatus,
    StorageDeletion,
)
from qumind.core.documents.schemas import DocumentChanges
from tests.fakes.file_store import FakeFileStore

__all__ = [
    "FakeCollections",
    "FakeDeletions",
    "FakeDocuments",
    "FakeFileStore",
    "FakeFiles",
    "FakeTopicDetacher",
]


class FakeCollections:
    def __init__(self) -> None:
        self.rows: dict[uuid.UUID, Collection] = {}

    async def upsert(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        external_key: str,
        *,
        title: str | None,
        clear_title: bool = False,
        metadata: dict[str, Any] | None,
    ) -> Collection:
        row = await self.get_by_key(session, namespace_id, external_key)
        now = datetime.now(UTC)
        if row is None:
            row = Collection(
                id=uuid.uuid4(),
                namespace_id=namespace_id,
                external_key=external_key,
                title=title,
                metadata_=metadata or {},
                created_at=now,
                updated_at=now,
            )
            self.rows[row.id] = row
            return row
        if title is not None:
            row.title = title
        elif clear_title:
            row.title = None
        if metadata is not None:
            row.metadata_ = metadata
        return row

    async def get_by_key(
        self, session: AsyncSession, namespace_id: uuid.UUID, external_key: str
    ) -> Collection | None:
        return next(
            (
                r
                for r in self.rows.values()
                if r.namespace_id == namespace_id and r.external_key == external_key
            ),
            None,
        )

    async def delete(
        self, session: AsyncSession, namespace_id: uuid.UUID, collection_id: uuid.UUID
    ) -> bool:
        row = self.rows.get(collection_id)
        if row is None or row.namespace_id != namespace_id:
            return False
        del self.rows[collection_id]
        return True


class FakeTopicDetacher:
    """Records ``detach_document`` calls as ``(collection_id, document_id)``."""

    def __init__(self, events: list[str] | None = None) -> None:
        self.calls: list[tuple[uuid.UUID, uuid.UUID]] = []
        self._events = events if events is not None else []

    async def detach_document(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        *,
        collection_id: uuid.UUID,
        document_id: uuid.UUID,
    ) -> int:
        self._events.append("detach_topics")
        self.calls.append((collection_id, document_id))
        return 0


class FakeDocuments:
    def __init__(self, events: list[str] | None = None) -> None:
        self.rows: dict[uuid.UUID, Document] = {}
        self._events = events if events is not None else []

    async def acquire_indexing_lock(
        self, session: AsyncSession, namespace_id: uuid.UUID, document_id: uuid.UUID
    ) -> None:
        self._events.append("document_lock")

    async def get_by_key(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        collection_id: uuid.UUID,
        external_key: str,
        *,
        for_update: bool = False,
    ) -> Document | None:
        return next(
            (
                r
                for r in self.rows.values()
                if (r.namespace_id, r.collection_id, r.external_key)
                == (namespace_id, collection_id, external_key)
            ),
            None,
        )

    async def insert_if_absent(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        collection_id: uuid.UUID,
        external_key: str,
        *,
        path: list[dict[str, Any]],
        title: str | None,
        metadata: dict[str, Any],
        content_hash: str | None,
        source_updated_at: datetime | None,
    ) -> Document | None:
        if await self.get_by_key(session, namespace_id, collection_id, external_key):
            return None
        now = datetime.now(UTC)
        row = Document(
            id=uuid.uuid4(),
            namespace_id=namespace_id,
            collection_id=collection_id,
            external_key=external_key,
            path=path,
            title=title,
            metadata_=metadata,
            content_hash=content_hash,
            indexed_content_hash=None,
            source_updated_at=source_updated_at,
            status=DocumentStatus.PENDING.value,
            index_error=None,
            created_at=now,
            updated_at=now,
        )
        self.rows[row.id] = row
        return row

    async def apply_changes(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        document_id: uuid.UUID,
        changes: DocumentChanges,
    ) -> Document | None:
        row = self.rows.get(document_id)
        if row is None or row.namespace_id != namespace_id:
            return None
        if changes.path is not None:
            row.path = changes.path
        if changes.title is not None:
            row.title = changes.title
        elif changes.clear_title:
            row.title = None
        if changes.metadata is not None:
            row.metadata_ = changes.metadata
        if changes.source_updated_at is not None:
            row.source_updated_at = changes.source_updated_at
        if changes.content_hash is not None:
            row.content_hash = changes.content_hash
        elif changes.clear_content_hash:
            row.content_hash = None
        if changes.reset_for_indexing:
            row.status = DocumentStatus.PENDING.value
            row.index_error = None
        return row

    async def delete(
        self, session: AsyncSession, namespace_id: uuid.UUID, document_id: uuid.UUID
    ) -> bool:
        row = self.rows.get(document_id)
        if row is None or row.namespace_id != namespace_id:
            return False
        del self.rows[document_id]
        return True


class FakeDeletions:
    def __init__(self) -> None:
        self.rows: list[StorageDeletion] = []

    async def insert(
        self, session: AsyncSession, namespace_id: uuid.UUID, storage_prefix: str
    ) -> StorageDeletion:
        row = StorageDeletion(
            id=uuid.uuid4(),
            namespace_id=namespace_id,
            storage_prefix=storage_prefix,
            attempts=0,
            next_attempt_at=datetime.now(UTC),
            last_error=None,
        )
        self.rows.append(row)
        return row

    async def get(
        self, session: AsyncSession, namespace_id: uuid.UUID, deletion_id: uuid.UUID
    ) -> StorageDeletion | None:
        return next(
            (r for r in self.rows if r.id == deletion_id and r.namespace_id == namespace_id), None
        )

    async def record_failure(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        deletion_id: uuid.UUID,
        *,
        error: str,
        next_attempt_at: datetime,
    ) -> StorageDeletion | None:
        row = await self.get(session, namespace_id, deletion_id)
        if row is None:
            return None
        row.attempts += 1
        row.last_error = error
        row.next_attempt_at = next_attempt_at
        return row

    async def delete(
        self, session: AsyncSession, namespace_id: uuid.UUID, deletion_id: uuid.UUID
    ) -> bool:
        row = await self.get(session, namespace_id, deletion_id)
        if row is None:
            return False
        self.rows.remove(row)
        return True


class FakeFiles:
    """In-memory ``DocumentFileStore``; ``events`` is shared with the other fakes for ordering."""

    def __init__(self, events: list[str] | None = None) -> None:
        self.rows: list[DocumentFile] = []
        self.events = events if events is not None else []

    async def get_current(
        self, session: AsyncSession, namespace_id: uuid.UUID, document_id: uuid.UUID
    ) -> DocumentFile | None:
        return next(
            (
                r
                for r in self.rows
                if r.namespace_id == namespace_id
                and r.document_id == document_id
                and r.superseded_at is None
            ),
            None,
        )

    async def supersede_current(
        self, session: AsyncSession, namespace_id: uuid.UUID, document_id: uuid.UUID
    ) -> bool:
        row = await self.get_current(session, namespace_id, document_id)
        if row is None:
            return False
        self.events.append("supersede")
        row.superseded_at = datetime.now(UTC)
        return True

    async def insert(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        document_id: uuid.UUID,
        *,
        file_id: uuid.UUID,
        origin: DocumentFileOrigin,
        storage_key: str,
        mime_type: str,
        size_bytes: int,
        content_hash: str,
        status: DocumentFileStatus = DocumentFileStatus.STORED,
    ) -> DocumentFile:
        self.events.append("insert_file")
        row = DocumentFile(
            id=file_id,
            namespace_id=namespace_id,
            document_id=document_id,
            origin=origin.value,
            storage_key=storage_key,
            mime_type=mime_type,
            size_bytes=size_bytes,
            content_hash=content_hash,
            status=status.value,
            superseded_at=None,
        )
        self.rows.append(row)
        return row

    async def insert_pending_fetch(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        document_id: uuid.UUID,
        *,
        file_id: uuid.UUID,
        storage_key: str,
        source_url: str,
    ) -> DocumentFile:
        self.events.append("insert_pending_fetch")
        row = DocumentFile(
            id=file_id,
            namespace_id=namespace_id,
            document_id=document_id,
            origin=DocumentFileOrigin.FETCH.value,
            storage_key=storage_key,
            source_url=source_url,
            status=DocumentFileStatus.PENDING.value,
            superseded_at=None,
        )
        self.rows.append(row)
        return row

    def _find(
        self, namespace_id: uuid.UUID, file_id: uuid.UUID, *, status: DocumentFileStatus
    ) -> DocumentFile | None:
        return next(
            (
                r
                for r in self.rows
                if r.id == file_id
                and r.namespace_id == namespace_id
                and r.superseded_at is None
                and r.status == status
            ),
            None,
        )

    async def mark_stored(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        file_id: uuid.UUID,
        *,
        content_hash: str,
        size_bytes: int,
        mime_type: str,
        source_url: str,
    ) -> bool:
        row = self._find(namespace_id, file_id, status=DocumentFileStatus.PENDING)
        if row is None:
            return False
        row.status = DocumentFileStatus.STORED.value
        row.content_hash, row.size_bytes, row.mime_type = content_hash, size_bytes, mime_type
        row.source_url = source_url
        return True

    async def mark_failed(
        self, session: AsyncSession, namespace_id: uuid.UUID, file_id: uuid.UUID
    ) -> bool:
        row = self._find(namespace_id, file_id, status=DocumentFileStatus.PENDING)
        if row is None:
            return False
        row.status = DocumentFileStatus.FAILED.value
        return True

    async def reset_to_pending(
        self, session: AsyncSession, namespace_id: uuid.UUID, file_id: uuid.UUID
    ) -> bool:
        row = self._find(namespace_id, file_id, status=DocumentFileStatus.FAILED)
        if row is None:
            return False
        row.status = DocumentFileStatus.PENDING.value
        return True
