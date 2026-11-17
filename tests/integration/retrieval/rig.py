"""Shared setup for retrieval integration tests: documents with paths and indexed chunks."""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.documents.models import EMBEDDING_DIMENSIONS, Document
from qumind.core.documents.repo import ChunkRepo, CollectionRepo, DocumentRepo
from qumind.core.documents.schemas import NewChunk
from qumind.core.retrieval.schemas import RetrievalScope
from tests.fakes.embedder import FakeEmbedder

MODEL = "fake-embedder-a"
OTHER_MODEL = "fake-embedder-b"
EMBEDDER = FakeEmbedder(EMBEDDING_DIMENSIONS)
COLLECTIONS = CollectionRepo()
DOCUMENTS = DocumentRepo()
CHUNKS = ChunkRepo()


def segment(key: str, sort_order: int) -> dict[str, Any]:
    return {"key": key, "title": key.title(), "sort_order": sort_order}


@dataclass(frozen=True, slots=True)
class Doc:
    namespace_id: uuid.UUID
    collection_id: uuid.UUID
    document_id: uuid.UUID
    chunk_ids: tuple[uuid.UUID, ...]


def ctx(namespace_id: uuid.UUID) -> RlsContext:
    return RlsContext(namespace_id=namespace_id)


def new_chunks(texts: Sequence[str], *, token_count: int | None = None) -> list[NewChunk]:
    return [
        NewChunk(
            ordinal=i,
            text=t,
            token_count=token_count if token_count is not None else len(t.split()),
            heading_trail=(),
            document_path=(),
            page_start=None,
            page_end=None,
            embedding=tuple(EMBEDDER.embed(t)),
        )
        for i, t in enumerate(texts)
    ]


async def make_collection(app_db: Database, namespace_id: uuid.UUID, key: str) -> uuid.UUID:
    async with app_db.unit_of_work(ctx(namespace_id)) as session:
        collection = await COLLECTIONS.upsert(session, namespace_id, key, title=None, metadata=None)
    return collection.id


async def make_document(  # fixture builder: every knob is a test input
    app_db: Database,
    namespace_id: uuid.UUID,
    collection_id: uuid.UUID,
    key: str,
    texts: Sequence[str],
    *,
    path: list[dict[str, Any]] | None = None,
    model: str = MODEL,
    token_count: int | None = None,
    content_hash: str = "h1",
    indexed: bool = True,
) -> Doc:
    """Insert a document with one chunk version; ``indexed`` swaps that version in as served."""
    async with app_db.unit_of_work(ctx(namespace_id)) as session:
        document = await DOCUMENTS.insert_if_absent(
            session,
            namespace_id,
            collection_id,
            key,
            path=path or [],
            title=None,
            metadata={},
            content_hash=content_hash,
            source_updated_at=None,
        )
        assert document is not None
        ids = await add_chunk_version(
            session,
            document,
            content_hash=content_hash,
            texts=texts,
            model=model,
            token_count=token_count,
        )
        if indexed:
            assert await DOCUMENTS.mark_indexed(
                session, namespace_id, document.id, content_hash=content_hash
            )
    return Doc(namespace_id, collection_id, document.id, tuple(ids))


async def add_chunk_version(
    session: AsyncSession,
    document: Document,
    *,
    content_hash: str,
    texts: Sequence[str],
    model: str,
    token_count: int | None = None,
) -> list[uuid.UUID]:
    return await CHUNKS.insert_version(
        session,
        document.namespace_id,
        collection_id=document.collection_id,
        document_id=document.id,
        content_hash=content_hash,
        embedding_model=model,
        chunks=new_chunks(texts, token_count=token_count),
    )


def scope_of(
    namespace_id: uuid.UUID,
    *collection_ids: uuid.UUID,
    path_prefix: tuple[str, ...] = (),
    model: str = MODEL,
) -> RetrievalScope:
    return RetrievalScope(
        namespace_id=namespace_id,
        collection_ids=collection_ids,
        embedding_model=model,
        path_prefix=path_prefix,
    )
