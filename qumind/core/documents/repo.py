"""Collection, document, and storage-deletion data access.

Takes a session from the unit of work; never opens transactions. Every method names the
owning ``namespace_id`` and filters by it, in addition to RLS.
"""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import delete, func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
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


class CollectionRepo:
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
        """Insert, or update only the provided fields (``None`` = keep). Returns the row.

        ``clear_title`` sets the title to NULL on an existing row (D27); ``title`` wins if both.
        """
        insert_values: dict[str, Any] = {"namespace_id": namespace_id, "external_key": external_key}
        set_values: dict[str, Any] = {"updated_at": func.now()}
        if title is not None:
            insert_values["title"] = title
            set_values["title"] = title
        elif clear_title:
            set_values["title"] = None
        if metadata is not None:
            insert_values["metadata"] = metadata
            set_values["metadata"] = metadata
        stmt = (
            pg_insert(Collection)
            .values(**insert_values)
            .on_conflict_do_update(
                constraint="uq_collection_namespace_id_external_key", set_=set_values
            )
            # Conflict target rows are always in this namespace (the unique includes it).
            .returning(Collection)
            .execution_options(populate_existing=True)
        )
        return (await session.execute(stmt)).scalar_one()

    async def get_by_key(
        self, session: AsyncSession, namespace_id: uuid.UUID, external_key: str
    ) -> Collection | None:
        stmt = select(Collection).where(
            Collection.namespace_id == namespace_id, Collection.external_key == external_key
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    async def get_by_id(
        self, session: AsyncSession, namespace_id: uuid.UUID, collection_id: uuid.UUID
    ) -> Collection | None:
        stmt = select(Collection).where(
            Collection.namespace_id == namespace_id, Collection.id == collection_id
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    async def delete(
        self, session: AsyncSession, namespace_id: uuid.UUID, collection_id: uuid.UUID
    ) -> bool:
        """Hard delete; documents and file rows go with it (composite FK cascade)."""
        stmt = (
            delete(Collection)
            .where(Collection.namespace_id == namespace_id, Collection.id == collection_id)
            .returning(Collection.id)
        )
        return (await session.execute(stmt)).scalar_one_or_none() is not None


class DocumentRepo:
    async def get_by_key(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        collection_id: uuid.UUID,
        external_key: str,
        *,
        for_update: bool = False,
    ) -> Document | None:
        stmt = select(Document).where(
            Document.namespace_id == namespace_id,
            Document.collection_id == collection_id,
            Document.external_key == external_key,
        )
        if for_update:
            stmt = stmt.with_for_update().execution_options(populate_existing=True)
        return (await session.execute(stmt)).scalar_one_or_none()

    async def get_by_id(
        self, session: AsyncSession, namespace_id: uuid.UUID, document_id: uuid.UUID
    ) -> Document | None:
        stmt = select(Document).where(
            Document.namespace_id == namespace_id, Document.id == document_id
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    async def list_by_collection(
        self, session: AsyncSession, namespace_id: uuid.UUID, collection_id: uuid.UUID
    ) -> list[Document]:
        stmt = (
            select(Document)
            .where(Document.namespace_id == namespace_id, Document.collection_id == collection_id)
            .order_by(Document.external_key)
        )
        return list((await session.execute(stmt)).scalars())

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
        """Insert a ``pending`` document; ``None`` when a concurrent writer created it first."""
        stmt = (
            pg_insert(Document)
            .values(
                namespace_id=namespace_id,
                collection_id=collection_id,
                external_key=external_key,
                path=path,
                title=title,
                metadata=metadata,
                content_hash=content_hash,
                source_updated_at=source_updated_at,
                status=DocumentStatus.PENDING.value,
            )
            .on_conflict_do_nothing(
                constraint="uq_document_namespace_id_collection_id_external_key"
            )
            .returning(Document)
            .execution_options(populate_existing=True)
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    async def apply_changes(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        document_id: uuid.UUID,
        changes: DocumentChanges,
    ) -> Document | None:
        """Apply the provided column changes; ``None`` if the document is not in this namespace."""
        values: dict[str, Any] = {"updated_at": func.now()}
        for column, value in (
            ("path", changes.path),
            ("title", changes.title),
            ("metadata", changes.metadata),
            ("source_updated_at", changes.source_updated_at),
            ("content_hash", changes.content_hash),
        ):
            if value is not None:
                values[column] = value
        if changes.clear_title and changes.title is None:
            values["title"] = None
        if changes.reset_for_indexing:
            values["status"] = DocumentStatus.PENDING.value
            values["index_error"] = None
        stmt = (
            update(Document)
            .where(Document.namespace_id == namespace_id, Document.id == document_id)
            .values(**values)
            .returning(Document)
            .execution_options(populate_existing=True, synchronize_session=False)
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    async def delete(
        self, session: AsyncSession, namespace_id: uuid.UUID, document_id: uuid.UUID
    ) -> bool:
        """Hard delete; file rows go with it (composite FK cascade)."""
        stmt = (
            delete(Document)
            .where(Document.namespace_id == namespace_id, Document.id == document_id)
            .returning(Document.id)
        )
        return (await session.execute(stmt)).scalar_one_or_none() is not None


class DocumentFileRepo:
    """Content source versions; ``superseded_at IS NULL`` marks the current one (D26)."""

    async def get_current(
        self, session: AsyncSession, namespace_id: uuid.UUID, document_id: uuid.UUID
    ) -> DocumentFile | None:
        stmt = select(DocumentFile).where(
            DocumentFile.namespace_id == namespace_id,
            DocumentFile.document_id == document_id,
            DocumentFile.superseded_at.is_(None),
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    async def supersede_current(
        self, session: AsyncSession, namespace_id: uuid.UUID, document_id: uuid.UUID
    ) -> bool:
        """Mark the current row superseded. ``False`` when the document had no current source."""
        stmt = (
            update(DocumentFile)
            .where(
                DocumentFile.namespace_id == namespace_id,
                DocumentFile.document_id == document_id,
                DocumentFile.superseded_at.is_(None),
            )
            .values(superseded_at=func.now(), updated_at=func.now())
            .returning(DocumentFile.id)
            .execution_options(synchronize_session=False)
        )
        return (await session.execute(stmt)).scalar_one_or_none() is not None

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
        """Insert a current row. Supersede the previous one first (partial unique index)."""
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
        )
        session.add(row)
        await session.flush()
        return row

    async def list_for_document(
        self, session: AsyncSession, namespace_id: uuid.UUID, document_id: uuid.UUID
    ) -> list[DocumentFile]:
        """All versions, oldest first (the current one is last)."""
        stmt = (
            select(DocumentFile)
            .where(
                DocumentFile.namespace_id == namespace_id,
                DocumentFile.document_id == document_id,
            )
            .order_by(DocumentFile.superseded_at.asc().nulls_last(), DocumentFile.created_at)
        )
        return list((await session.execute(stmt)).scalars())


class StorageDeletionRepo:
    async def insert(
        self, session: AsyncSession, namespace_id: uuid.UUID, storage_prefix: str
    ) -> StorageDeletion:
        row = StorageDeletion(namespace_id=namespace_id, storage_prefix=storage_prefix)
        session.add(row)
        await session.flush()
        return row

    async def get(
        self, session: AsyncSession, namespace_id: uuid.UUID, deletion_id: uuid.UUID
    ) -> StorageDeletion | None:
        stmt = select(StorageDeletion).where(
            StorageDeletion.namespace_id == namespace_id, StorageDeletion.id == deletion_id
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    async def list_for_namespace(
        self, session: AsyncSession, namespace_id: uuid.UUID
    ) -> list[StorageDeletion]:
        stmt = (
            select(StorageDeletion)
            .where(StorageDeletion.namespace_id == namespace_id)
            .order_by(StorageDeletion.created_at, StorageDeletion.id)
        )
        return list((await session.execute(stmt)).scalars())

    async def record_failure(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        deletion_id: uuid.UUID,
        *,
        error: str,
        next_attempt_at: datetime,
    ) -> StorageDeletion | None:
        stmt = (
            update(StorageDeletion)
            .where(StorageDeletion.namespace_id == namespace_id, StorageDeletion.id == deletion_id)
            .values(
                attempts=StorageDeletion.attempts + 1,
                last_error=error,
                next_attempt_at=next_attempt_at,
                updated_at=func.now(),
            )
            .returning(StorageDeletion)
            .execution_options(populate_existing=True, synchronize_session=False)
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    async def delete(
        self, session: AsyncSession, namespace_id: uuid.UUID, deletion_id: uuid.UUID
    ) -> bool:
        stmt = (
            delete(StorageDeletion)
            .where(StorageDeletion.namespace_id == namespace_id, StorageDeletion.id == deletion_id)
            .returning(StorageDeletion.id)
        )
        return (await session.execute(stmt)).scalar_one_or_none() is not None
