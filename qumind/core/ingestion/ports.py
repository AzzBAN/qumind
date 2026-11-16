"""Ports of the indexing service: the persistence and model collaborators it depends on.

``IndexingService`` depends on these Protocols, not on the repos, so unit tests can use
in-memory fakes. ``DocumentRepo``, ``CollectionRepo``, ``DocumentFileRepo``, ``ChunkRepo``,
``TopicService``, ``TopicExtractor``, and the ``embedder`` role satisfy them.
"""

import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from typing import Any, Protocol

from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.db.rls import RlsContext
from qumind.core.documents.models import Collection, Document, DocumentFile
from qumind.core.documents.schemas import NewChunk
from qumind.core.ingestion.chunker import Chunk
from qumind.core.ingestion.parsers import ParsedDocument
from qumind.core.llm.schemas import Embeddings
from qumind.core.llm.usage import UsageRecorder
from qumind.core.metering.schemas import UsageSourceRef
from qumind.core.topics.schemas import ChunkText, EmbeddedTopics, TopicExtraction, TopicMergeResult

type WriteFence = Callable[[AsyncSession, uuid.UUID], Awaitable[None]]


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


class TopicExtracting(Protocol):
    async def extract(
        self, chunks: Sequence[ChunkText], *, recorder: UsageRecorder
    ) -> TopicExtraction: ...


class TopicMerger(Protocol):
    async def merge_document_topics(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        *,
        collection_id: uuid.UUID,
        document_id: uuid.UUID,
        topics: EmbeddedTopics,
        chunk_ids: Mapping[int, uuid.UUID],
    ) -> TopicMergeResult: ...
