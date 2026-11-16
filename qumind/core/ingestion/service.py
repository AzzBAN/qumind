"""Indexing orchestrator (spec §6.5, plan P1-27): parse, chunk, embed, then swap atomically.

``IndexingService.index_document(namespace_id, document_id, expected_hash)`` runs in three
short phases, so no database transaction is ever open while files are read or models called
(D25):

1. **Plan** (fenced read transaction): take the per-document advisory lock, load the document
   and its current source row, and apply the no-op checks.
2. **Build** (no transaction): read the source bytes from the file store, check their SHA-256
   against ``expected_hash``, parse by the row's ``mime_type``, chunk in a worker thread,
   and embed. Source objects are immutable, so the bytes for ``expected_hash`` stay readable
   even if a newer ``PUT`` lands meanwhile.
3. **Swap** (one fenced transaction): lock the document (advisory lock, then ``FOR UPDATE``),
   re-check the hashes, insert the new chunks, delete every other version's chunks, and set
   ``indexed_content_hash`` and ``status``. The previous version is served until this commit.
   Because the chunks are written inside the swap transaction, a run that lost to a newer
   ``PUT`` writes nothing at all (it is discarded instead of cleaned up).

Concurrent runs for one document queue on the advisory lock around each short transaction,
but not around the build phase: parallel runs for one hash may both do the paid build work
(file read, parse, embed). The swap re-check then discards the loser, so chunks are never
duplicated. Serializing the build phase is the job of enqueue dedup (P1-28/P1-41). A run is a
no-op when ``expected_hash`` is already the ``indexed_content_hash`` or is no longer the
``content_hash``.

A failure in the build or swap phase marks the document ``failed`` with a client-safe
``index_error`` (``code``, ``message``, optional ``data``; never document text), removes any
chunks of the failed version, and leaves the previously indexed version served. Errors that
are not about this document's content (a purging namespace, misconfigured models, database
failures) propagate for the queue to retry or surface. So does ``ModelUnavailable`` unless
``is_final_attempt`` (a transient outage is retried, and parked only after the last try), and
a ``ModelRequestRejected`` whose status is not a content rejection (400/413/422): 401/403/404
and the like are deployment faults. Every write goes through the namespace
write fence, so a purge aborts indexing with ``NamespacePurging``.
"""

import asyncio
import uuid
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final, Protocol

from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.db.rls import RlsContext
from qumind.core.documents.errors import NonFiniteEmbedding
from qumind.core.documents.hashing import hash_bytes
from qumind.core.documents.models import (
    Collection,
    Document,
    DocumentFile,
    DocumentFileStatus,
    DocumentStatus,
)
from qumind.core.documents.repo import ChunkRepo, CollectionRepo, DocumentFileRepo, DocumentRepo
from qumind.core.documents.schemas import NewChunk
from qumind.core.documents.storage import FileStore, StoredFileMissing
from qumind.core.errors import QumindError
from qumind.core.ingestion.chunker import Chunk
from qumind.core.ingestion.errors import (
    DocumentParseError,
    NoExtractableText,
    SourceUnavailable,
    TooManyChunks,
    UnsupportedMediaType,
)
from qumind.core.ingestion.parsers import ParsedDocument, parse_document
from qumind.core.llm.errors import ModelRequestRejected, ModelResponseInvalid, ModelUnavailable
from qumind.core.llm.schemas import Embeddings
from qumind.core.llm.usage import UsageRecorder
from qumind.core.metering.schemas import IndexingUsage, UsageSourceRef
from qumind.core.observability import get_logger
from qumind.core.tenancy.service import acquire_write_fence

__all__ = ["IndexOutcome", "IndexResult", "IndexingService"]

_log = get_logger(__name__)

type WriteFence = Callable[[AsyncSession, uuid.UUID], Awaitable[None]]

# Errors about this document's content or its model calls: recorded as ``index_error`` and
# the document is marked ``failed``. Anything else propagates (see module docstring).
_DOCUMENT_FAILURES: Final = (
    DocumentParseError,
    UnsupportedMediaType,
    TooManyChunks,
    SourceUnavailable,
    NonFiniteEmbedding,
    ModelUnavailable,
    ModelRequestRejected,
    ModelResponseInvalid,
)

# HTTP statuses where the model server refused this request because of its content.
_CONTENT_REJECTION_STATUSES: Final = frozenset({400, 413, 422})


def _is_parked(error: QumindError, *, is_final_attempt: bool) -> bool:
    """Whether ``error`` is recorded on the document (True) or propagates (False)."""
    if isinstance(error, ModelUnavailable):
        return is_final_attempt  # transient: retried until the last attempt
    if isinstance(error, ModelRequestRejected):
        return error.status_code in _CONTENT_REJECTION_STATUSES
    return True


class IndexOutcome(StrEnum):
    INDEXED = "indexed"
    FAILED = "failed"
    ALREADY_INDEXED = "already_indexed"  # no-op: expected_hash is the served version
    STALE = "stale"  # no-op: expected_hash is no longer the document's content_hash
    MISSING = "missing"  # no-op: the document (or its collection) was deleted


@dataclass(frozen=True, slots=True)
class IndexResult:
    outcome: IndexOutcome
    chunk_count: int = 0
    error_code: str | None = None


class UnitOfWork(Protocol):
    def unit_of_work(self, context: RlsContext) -> AbstractAsyncContextManager[AsyncSession]: ...


class RecorderFactory(Protocol):
    def recorder_for(self, source: UsageSourceRef) -> UsageRecorder: ...


class DocumentIndexStore(Protocol):
    async def get_by_id(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        document_id: uuid.UUID,
        *,
        for_update: bool = False,
    ) -> Document | None: ...

    async def acquire_indexing_lock(
        self, session: AsyncSession, namespace_id: uuid.UUID, document_id: uuid.UUID
    ) -> None: ...

    async def mark_indexed(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        document_id: uuid.UUID,
        *,
        content_hash: str,
    ) -> bool: ...

    async def mark_failed(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        document_id: uuid.UUID,
        *,
        content_hash: str,
        index_error: dict[str, Any],
    ) -> bool: ...


class CollectionLookup(Protocol):
    async def get_by_id(
        self, session: AsyncSession, namespace_id: uuid.UUID, collection_id: uuid.UUID
    ) -> Collection | None: ...


class SourceLookup(Protocol):
    async def get_current(
        self, session: AsyncSession, namespace_id: uuid.UUID, document_id: uuid.UUID
    ) -> DocumentFile | None: ...


class ChunkStore(Protocol):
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
    ) -> list[uuid.UUID]: ...

    async def delete_version(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        document_id: uuid.UUID,
        content_hash: str,
    ) -> int: ...

    async def delete_other_versions(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        document_id: uuid.UUID,
        *,
        keep_content_hash: str,
    ) -> int: ...


class ChunkEmbedder(Protocol):
    async def embed(self, texts: Sequence[str], *, recorder: UsageRecorder) -> Embeddings: ...


class DocumentChunker(Protocol):
    """Synchronous and CPU-bound; the service calls it through ``asyncio.to_thread``."""

    def chunk(
        self, document: ParsedDocument, *, document_path: Sequence[str] = ()
    ) -> tuple[Chunk, ...]: ...


@dataclass(frozen=True, slots=True)
class _Plan:
    """What phase 1 learned; everything phase 2 and 3 need, with no ORM rows."""

    usage: IndexingUsage
    document_path: tuple[str, ...]
    storage_key: str | None  # None: no usable current source for the expected hash
    mime_type: str | None  # None whenever storage_key is None


class IndexingService:
    def __init__(
        self,
        *,
        db: UnitOfWork,
        file_store: FileStore,
        embedder: ChunkEmbedder,
        chunker: DocumentChunker,
        recorders: RecorderFactory,
        documents: DocumentIndexStore | None = None,
        collections: CollectionLookup | None = None,
        files: SourceLookup | None = None,
        chunks: ChunkStore | None = None,
        fence: WriteFence = acquire_write_fence,
    ) -> None:
        self._db = db
        self._file_store = file_store
        self._embedder = embedder
        self._chunker = chunker
        self._recorders = recorders
        self._documents: DocumentIndexStore = documents or DocumentRepo()
        self._collections: CollectionLookup = collections or CollectionRepo()
        self._files: SourceLookup = files or DocumentFileRepo()
        self._chunks: ChunkStore = chunks or ChunkRepo()
        self._fence = fence

    async def index_document(
        self,
        namespace_id: uuid.UUID,
        document_id: uuid.UUID,
        expected_hash: str,
        *,
        is_final_attempt: bool = True,
    ) -> IndexResult:
        plan = await self._plan(namespace_id, document_id, expected_hash)
        if isinstance(plan, IndexResult):
            return plan
        try:
            chunks = await self._build_chunks(plan, expected_hash)
            embeddings = await self._embed(plan, chunks)
            return await self._swap(namespace_id, document_id, expected_hash, chunks, embeddings)
        except _DOCUMENT_FAILURES as error:
            if not _is_parked(error, is_final_attempt=is_final_attempt):
                raise
            return await self._fail(namespace_id, document_id, expected_hash, error)

    # Phase 1: plan -------------------------------------------------------------------

    async def _plan(
        self, namespace_id: uuid.UUID, document_id: uuid.UUID, expected_hash: str
    ) -> _Plan | IndexResult:
        async with self._db.unit_of_work(RlsContext(namespace_id=namespace_id)) as session:
            await self._fence(session, namespace_id)
            await self._documents.acquire_indexing_lock(session, namespace_id, document_id)
            document = await self._documents.get_by_id(session, namespace_id, document_id)
            if document is None:
                return IndexResult(IndexOutcome.MISSING)
            skipped = _skip(document, expected_hash)
            if skipped is not None:
                if skipped.outcome is IndexOutcome.ALREADY_INDEXED:
                    await self._heal_status(session, document)
                return skipped
            collection = await self._collections.get_by_id(
                session, namespace_id, document.collection_id
            )
            if collection is None:
                return IndexResult(IndexOutcome.MISSING)
            source = await self._files.get_current(session, namespace_id, document_id)
            usable = (
                source is not None
                and source.status == DocumentFileStatus.STORED
                and source.content_hash == expected_hash
            )
            return _Plan(
                usage=IndexingUsage(
                    namespace_id=namespace_id,
                    document_id=document_id,
                    document_key=document.external_key,
                    collection_key=collection.external_key,
                ),
                document_path=tuple(str(segment["key"]) for segment in document.path),
                storage_key=source.storage_key if source is not None and usable else None,
                mime_type=source.mime_type if source is not None and usable else None,
            )

    async def _heal_status(self, session: AsyncSession, document: Document) -> None:
        """The served version is already ``content_hash`` (e.g. content reverted to it), but
        the row still says ``pending``/``failed`` from the interim ``PUT``: fix the status.
        """
        if document.status == DocumentStatus.INDEXED or document.content_hash is None:
            return
        await self._documents.mark_indexed(
            session, document.namespace_id, document.id, content_hash=document.content_hash
        )

    # Phase 2: build (no transaction open) --------------------------------------------

    async def _build_chunks(self, plan: _Plan, expected_hash: str) -> tuple[Chunk, ...]:
        if plan.storage_key is None or plan.mime_type is None:
            raise SourceUnavailable
        try:
            data = await self._file_store.get(plan.storage_key)
        except StoredFileMissing as error:
            raise SourceUnavailable from error
        if hash_bytes(data) != expected_hash:
            raise SourceUnavailable
        parsed = await parse_document(data, plan.mime_type)
        chunks = await asyncio.to_thread(
            self._chunker.chunk, parsed, document_path=plan.document_path
        )
        if not chunks:
            raise NoExtractableText(plan.mime_type, page_count=parsed.page_count)
        return chunks

    async def _embed(self, plan: _Plan, chunks: Sequence[Chunk]) -> Embeddings:
        recorder = self._recorders.recorder_for(plan.usage)
        return await self._embedder.embed([c.text for c in chunks], recorder=recorder)

    # Phase 3: swap or fail -----------------------------------------------------------

    async def _swap(
        self,
        namespace_id: uuid.UUID,
        document_id: uuid.UUID,
        expected_hash: str,
        chunks: Sequence[Chunk],
        embeddings: Embeddings,
    ) -> IndexResult:
        async with self._db.unit_of_work(RlsContext(namespace_id=namespace_id)) as session:
            await self._fence(session, namespace_id)
            await self._documents.acquire_indexing_lock(session, namespace_id, document_id)
            document = await self._documents.get_by_id(
                session, namespace_id, document_id, for_update=True
            )
            if document is None:
                return IndexResult(IndexOutcome.MISSING)
            skipped = _skip(document, expected_hash)
            if skipped is not None:
                # A newer PUT (or a run that finished first) wins; this run wrote nothing.
                return skipped
            await self._chunks.insert_version(
                session,
                namespace_id,
                collection_id=document.collection_id,
                document_id=document_id,
                content_hash=expected_hash,
                embedding_model=embeddings.model,
                chunks=[
                    NewChunk(
                        ordinal=chunk.ordinal,
                        text=chunk.text,
                        token_count=chunk.token_count,
                        heading_trail=chunk.heading_trail,
                        document_path=chunk.document_path,
                        page_start=chunk.page_start,
                        page_end=chunk.page_end,
                        embedding=vector,
                    )
                    for chunk, vector in zip(chunks, embeddings.vectors, strict=True)
                ],
            )
            await self._chunks.delete_other_versions(
                session, namespace_id, document_id, keep_content_hash=expected_hash
            )
            marked = await self._documents.mark_indexed(
                session, namespace_id, document_id, content_hash=expected_hash
            )
            if not marked:
                # Unreachable under the lock and the re-check above; raising rolls back the
                # chunk writes rather than leaving chunks for a hash that is not served.
                raise RuntimeError("mark_indexed matched no row inside the locked swap")
        return IndexResult(IndexOutcome.INDEXED, chunk_count=len(chunks))

    async def _fail(
        self,
        namespace_id: uuid.UUID,
        document_id: uuid.UUID,
        expected_hash: str,
        error: QumindError,
    ) -> IndexResult:
        async with self._db.unit_of_work(RlsContext(namespace_id=namespace_id)) as session:
            await self._fence(session, namespace_id)
            await self._documents.acquire_indexing_lock(session, namespace_id, document_id)
            document = await self._documents.get_by_id(
                session, namespace_id, document_id, for_update=True
            )
            if document is None:
                return IndexResult(IndexOutcome.MISSING)
            if document.content_hash != expected_hash:
                return IndexResult(IndexOutcome.STALE)  # a newer PUT owns the document now
            if document.indexed_content_hash == expected_hash:
                return IndexResult(IndexOutcome.ALREADY_INDEXED)  # a parallel run won
            # Defensive (N5): under the current design chunks never exist for an unswapped
            # hash, since they are only written inside the swap transaction.
            await self._chunks.delete_version(session, namespace_id, document_id, expected_hash)
            await self._documents.mark_failed(
                session,
                namespace_id,
                document_id,
                content_hash=expected_hash,
                index_error=_index_error(error),
            )
        _log.warning(
            "document_indexing_failed",
            namespace_id=str(namespace_id),
            document_id=str(document_id),
            code=error.code,
        )
        return IndexResult(IndexOutcome.FAILED, error_code=error.code)


def _skip(document: Document, expected_hash: str) -> IndexResult | None:
    if document.content_hash != expected_hash:
        return IndexResult(IndexOutcome.STALE)
    if document.indexed_content_hash == expected_hash:
        return IndexResult(IndexOutcome.ALREADY_INDEXED)
    return None


def _index_error(error: QumindError) -> dict[str, Any]:
    """Client-safe: stable code, generic message, and the error's own safe ``data``."""
    value: dict[str, Any] = {"code": error.code, "message": error.message}
    if error.data:
        value["data"] = dict(error.data)
    return value
