"""In-memory stores implementing the service's repo Protocols (no DB, no mocks)."""

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.documents.models import Collection, Document, DocumentStatus, StorageDeletion
from qumind.core.documents.schemas import DocumentChanges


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


class FakeDocuments:
    def __init__(self) -> None:
        self.rows: dict[uuid.UUID, Document] = {}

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
        if changes.metadata is not None:
            row.metadata_ = changes.metadata
        if changes.source_updated_at is not None:
            row.source_updated_at = changes.source_updated_at
        if changes.content_hash is not None:
            row.content_hash = changes.content_hash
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
