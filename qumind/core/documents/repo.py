"""Collection, document, file, chunk, and storage-deletion data access.

Takes a session from the unit of work; never opens transactions. Every method names the
owning ``namespace_id`` and filters by it, in addition to RLS. The one exception is
``ChunkRepo.embedding_column_dimensions``, which reads the system catalog, not a table row.
"""

import math
import uuid
from collections.abc import Sequence
from datetime import datetime
from typing import Any, Final

from sqlalchemy import (
    ColumnElement,
    Text,
    cast,
    delete,
    func,
    insert,
    literal,
    select,
    text,
    update,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer

from qumind.core.documents.errors import NonFiniteEmbedding
from qumind.core.documents.models import (
    EMBEDDING_DIMENSIONS,
    Chunk,
    Collection,
    Document,
    DocumentFile,
    DocumentFileOrigin,
    DocumentFileStatus,
    DocumentStatus,
    StorageDeletion,
    Vector,
)
from qumind.core.documents.schemas import DocumentChanges, NewChunk
from qumind.core.llm.errors import DimensionSource, EmbeddingDimensionMismatch

# Rows per multi-row INSERT. 14 parameters per row keeps a batch far below asyncpg's 32767
# bind limit, and a 1024-dim text literal is ~20 KB, so a batch stays near 2 MB.
CHUNK_INSERT_BATCH_SIZE: Final = 100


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
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        document_id: uuid.UUID,
        *,
        for_update: bool = False,
    ) -> Document | None:
        stmt = select(Document).where(
            Document.namespace_id == namespace_id, Document.id == document_id
        )
        if for_update:
            stmt = stmt.with_for_update().execution_options(populate_existing=True)
        return (await session.execute(stmt)).scalar_one_or_none()

    async def acquire_indexing_lock(
        self, session: AsyncSession, namespace_id: uuid.UUID, document_id: uuid.UUID
    ) -> None:
        """Transaction-scoped advisory lock serializing indexing steps for one document (§6.5).

        Blocks until any other transaction holding it for the same document ends. The key
        includes the namespace. Two keys can hash to the same 64-bit lock id, which is
        possible but negligible and only causes extra serialization, never a wrong result.
        """
        key = f"document-index:{namespace_id}:{document_id}"
        await session.execute(
            text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"), {"key": key}
        )

    async def mark_indexed(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        document_id: uuid.UUID,
        *,
        content_hash: str,
    ) -> bool:
        """Swap in ``content_hash`` as the served version and mark ``indexed``.

        Only matches while ``content_hash`` is still the document's latest content, so a
        newer ``PUT`` is never overwritten. ``False`` when nothing matched.
        """
        stmt = (
            update(Document)
            .where(
                Document.namespace_id == namespace_id,
                Document.id == document_id,
                Document.content_hash == content_hash,
            )
            .values(
                indexed_content_hash=content_hash,
                status=DocumentStatus.INDEXED.value,
                index_error=None,
                updated_at=func.now(),
            )
            .returning(Document.id)
            .execution_options(synchronize_session=False)
        )
        return (await session.execute(stmt)).scalar_one_or_none() is not None

    async def mark_failed(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        document_id: uuid.UUID,
        *,
        content_hash: str,
        index_error: dict[str, Any],
    ) -> bool:
        """Set ``failed`` plus ``index_error`` (the served version is left alone).

        Only matches while ``content_hash`` is still the document's latest content.
        """
        stmt = (
            update(Document)
            .where(
                Document.namespace_id == namespace_id,
                Document.id == document_id,
                Document.content_hash == content_hash,
            )
            .values(
                status=DocumentStatus.FAILED.value, index_error=index_error, updated_at=func.now()
            )
            .returning(Document.id)
            .execution_options(synchronize_session=False)
        )
        return (await session.execute(stmt)).scalar_one_or_none() is not None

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


class ChunkRepo:
    """Chunk sets per document version (B17): ``content_hash`` names the source version.

    Vectors are bound as pgvector text literals cast to ``vector(N)`` in SQL, so no client
    codec (and no numpy) is needed. Reads never load ``embedding`` (it is deferred with
    ``raiseload``); vector search lives in ``core/retrieval``.
    """

    def __init__(self, *, insert_batch_size: int = CHUNK_INSERT_BATCH_SIZE) -> None:
        if insert_batch_size < 1:
            msg = f"insert_batch_size must be positive, got {insert_batch_size}"
            raise ValueError(msg)
        self._batch_size = insert_batch_size

    async def insert_version(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        *,
        collection_id: uuid.UUID,
        document_id: uuid.UUID,
        content_hash: str,
        embedding_model: str,
        chunks: Sequence[NewChunk],
    ) -> list[uuid.UUID]:
        """Insert one version's chunks, one multi-row ``INSERT`` per batch; ids in input order.

        Every row gets the same ``embedding_model``, so one set never mixes models.
        ``collection_id`` must be the document's collection (the caller reads it from the
        document row; the composite FK rejects any other). Raises
        ``EmbeddingDimensionMismatch`` before writing anything if a vector does not fit the
        column, and ``NonFiniteEmbedding`` if any vector holds NaN or +/-inf.
        """
        for chunk in chunks:
            _require_column_dimensions(chunk.embedding)
            _require_finite(chunk.ordinal, chunk.embedding)
        ids = [uuid.uuid4() for _ in chunks]
        rows = [
            {
                "id": chunk_id,
                "namespace_id": namespace_id,
                "collection_id": collection_id,
                "document_id": document_id,
                "content_hash": content_hash,
                "ordinal": chunk.ordinal,
                "text": chunk.text,
                "token_count": chunk.token_count,
                "heading_trail": list(chunk.heading_trail),
                "document_path": list(chunk.document_path),
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "embedding": _vector_param(chunk.embedding),
                "embedding_model": embedding_model,
            }
            for chunk_id, chunk in zip(ids, chunks, strict=True)
        ]
        for start in range(0, len(rows), self._batch_size):
            await session.execute(insert(Chunk).values(rows[start : start + self._batch_size]))
        return ids

    async def list_version(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        document_id: uuid.UUID,
        content_hash: str,
    ) -> list[Chunk]:
        """One version's chunks by ordinal, without embeddings (accessing one raises)."""
        stmt = (
            select(Chunk)
            .options(defer(Chunk.embedding, raiseload=True))
            .where(
                Chunk.namespace_id == namespace_id,
                Chunk.document_id == document_id,
                Chunk.content_hash == content_hash,
            )
            .order_by(Chunk.ordinal)
        )
        return list((await session.execute(stmt)).scalars())

    async def delete_version(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        document_id: uuid.UUID,
        content_hash: str,
    ) -> int:
        """Delete one version's chunks (failed or discarded run cleanup). Returns the count."""
        stmt = (
            delete(Chunk)
            .where(
                Chunk.namespace_id == namespace_id,
                Chunk.document_id == document_id,
                Chunk.content_hash == content_hash,
            )
            .returning(Chunk.id)
        )
        return len((await session.execute(stmt)).scalars().all())

    async def delete_other_versions(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        document_id: uuid.UUID,
        *,
        keep_content_hash: str,
    ) -> int:
        """Delete every chunk of the document except ``keep_content_hash``'s (the swap's
        cleanup step, in the same transaction as the hash swap). Returns the count.
        """
        stmt = (
            delete(Chunk)
            .where(
                Chunk.namespace_id == namespace_id,
                Chunk.document_id == document_id,
                Chunk.content_hash != keep_content_hash,
            )
            .returning(Chunk.id)
        )
        return len((await session.execute(stmt)).scalars().all())

    async def embedding_column_dimensions(self, session: AsyncSession) -> int | None:
        """The ``chunk.embedding`` column's ``vector(N)`` size from the catalog, for the B3
        startup check. ``None`` if the column is missing, not a vector, or unsized.
        """
        stmt = text(
            "SELECT a.atttypmod FROM pg_attribute a JOIN pg_type t ON t.oid = a.atttypid "
            "WHERE a.attrelid = to_regclass(:table) AND a.attname = :column "
            "AND NOT a.attisdropped AND t.typname = 'vector'"
        )
        params = {"table": Chunk.__tablename__, "column": Chunk.embedding.key}
        typmod = (await session.execute(stmt, params)).scalar_one_or_none()
        return typmod if isinstance(typmod, int) and typmod > 0 else None


def _require_column_dimensions(embedding: Sequence[float]) -> None:
    if len(embedding) != EMBEDDING_DIMENSIONS:
        raise EmbeddingDimensionMismatch(
            expected=EMBEDDING_DIMENSIONS, actual=len(embedding), source=DimensionSource.DATABASE
        )


def _require_finite(ordinal: int, embedding: Sequence[float]) -> None:
    if not all(math.isfinite(x) for x in embedding):
        raise NonFiniteEmbedding(ordinal=ordinal)


def _vector_param(embedding: Sequence[float]) -> ColumnElement[Any]:
    """``CAST(:p::VARCHAR AS vector(N))`` with the pgvector text form ``[x1,x2,...]``.

    ``repr`` gives the shortest round-trip form of each float; pgvector stores float4.
    Callers must reject non-finite values first (``_require_finite``).
    """
    literal_text = "[" + ",".join(repr(float(x)) for x in embedding) + "]"
    return cast(literal(literal_text, Text()), Vector(EMBEDDING_DIMENSIONS))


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
