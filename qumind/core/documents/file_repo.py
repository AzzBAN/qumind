"""Content source rows (``document_file``): data access (spec D25, D26, D29).

Takes a session from the unit of work; never opens transactions. Every method names the owning
``namespace_id`` and filters by it, in addition to RLS.
"""

import uuid

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.documents.models import (
    DocumentFile,
    DocumentFileOrigin,
    DocumentFileStatus,
)
from qumind.core.documents.sources import strip_query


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
        """Mark the current row superseded. ``False`` when the document had no current source.

        A superseded fetch row is never fetched again, so its URL loses the query string (a
        signature may live there, O19).
        """
        current = await self.get_current(session, namespace_id, document_id)
        if current is None:
            return False
        values: dict[str, object] = {"superseded_at": func.now(), "updated_at": func.now()}
        if current.origin == DocumentFileOrigin.FETCH and current.source_url is not None:
            values["source_url"] = strip_query(current.source_url)
        stmt = (
            update(DocumentFile)
            .where(
                DocumentFile.namespace_id == namespace_id,
                DocumentFile.id == current.id,
                DocumentFile.superseded_at.is_(None),
            )
            .values(**values)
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
        """Insert a current ``pending`` fetch row (D29). Supersede the previous one first.

        The row has no content yet: ``content_hash``, ``size_bytes``, and ``mime_type`` stay
        ``NULL`` until ``mark_stored``. ``source_url`` is never returned to clients.
        """
        row = DocumentFile(
            id=file_id,
            namespace_id=namespace_id,
            document_id=document_id,
            origin=DocumentFileOrigin.FETCH.value,
            storage_key=storage_key,
            source_url=source_url,
            status=DocumentFileStatus.PENDING.value,
        )
        session.add(row)
        await session.flush()
        return row

    async def get(
        self, session: AsyncSession, namespace_id: uuid.UUID, file_id: uuid.UUID
    ) -> DocumentFile | None:
        stmt = select(DocumentFile).where(
            DocumentFile.namespace_id == namespace_id, DocumentFile.id == file_id
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    async def get_for_update(
        self, session: AsyncSession, namespace_id: uuid.UUID, file_id: uuid.UUID
    ) -> DocumentFile | None:
        """Row lock for the fetch swap; lock the document row first (D29 lock order)."""
        stmt = (
            select(DocumentFile)
            .where(DocumentFile.namespace_id == namespace_id, DocumentFile.id == file_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        return (await session.execute(stmt)).scalar_one_or_none()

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
        """``pending`` -> ``stored`` with the content facts; only while pending and current.

        ``source_url`` replaces the stored URL (the caller passes it with the query string
        stripped, O19). ``False`` when nothing matched.
        """
        stmt = (
            update(DocumentFile)
            .where(
                DocumentFile.namespace_id == namespace_id,
                DocumentFile.id == file_id,
                DocumentFile.status == DocumentFileStatus.PENDING.value,
                DocumentFile.superseded_at.is_(None),
            )
            .values(
                status=DocumentFileStatus.STORED.value,
                content_hash=content_hash,
                size_bytes=size_bytes,
                mime_type=mime_type,
                source_url=source_url,
                updated_at=func.now(),
            )
            .returning(DocumentFile.id)
            .execution_options(synchronize_session="fetch")
        )
        return (await session.execute(stmt)).scalar_one_or_none() is not None

    async def mark_failed(
        self, session: AsyncSession, namespace_id: uuid.UUID, file_id: uuid.UUID
    ) -> bool:
        """``pending`` -> ``failed``; only while pending and current. ``False`` otherwise."""
        stmt = (
            update(DocumentFile)
            .where(
                DocumentFile.namespace_id == namespace_id,
                DocumentFile.id == file_id,
                DocumentFile.status == DocumentFileStatus.PENDING.value,
                DocumentFile.superseded_at.is_(None),
            )
            .values(status=DocumentFileStatus.FAILED.value, updated_at=func.now())
            .returning(DocumentFile.id)
            .execution_options(synchronize_session="fetch")
        )
        return (await session.execute(stmt)).scalar_one_or_none() is not None

    async def reset_to_pending(
        self, session: AsyncSession, namespace_id: uuid.UUID, file_id: uuid.UUID
    ) -> bool:
        """``failed`` -> ``pending`` for a re-queued fetch (D16); only while current."""
        stmt = (
            update(DocumentFile)
            .where(
                DocumentFile.namespace_id == namespace_id,
                DocumentFile.id == file_id,
                DocumentFile.status == DocumentFileStatus.FAILED.value,
                DocumentFile.superseded_at.is_(None),
            )
            .values(status=DocumentFileStatus.PENDING.value, updated_at=func.now())
            .returning(DocumentFile.id)
            .execution_options(synchronize_session="fetch")
        )
        return (await session.execute(stmt)).scalar_one_or_none() is not None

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
