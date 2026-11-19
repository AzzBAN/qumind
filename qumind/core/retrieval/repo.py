"""Read-only data access for retrieval.

Takes a session from the caller's unit of work; never opens transactions. Every query filters
``namespace_id``, the collection allow-list, the active ``embedding_model``, and the served
version (``chunk.content_hash = document.indexed_content_hash``, spec §6.3) in the statement
itself, in addition to RLS. Chunk ``embedding`` is never loaded here.
"""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import ColumnElement, ScalarSelect, func, select
from sqlalchemy.dialects.postgresql import aggregate_order_by
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.documents.models import Chunk, Collection, Document
from qumind.core.retrieval.schemas import (
    ChunksByIds,
    RetrievalScope,
    RetrievedChunk,
    ServedChunk,
)
from qumind.core.topics.models import Topic, TopicChunk

__all__ = ["RetrievalRepo", "ServedTotals"]


@dataclass(frozen=True, slots=True)
class ServedTotals:
    chunk_count: int
    token_count: int


class RetrievalRepo:
    async def count_collections(
        self, session: AsyncSession, namespace_id: uuid.UUID, collection_ids: tuple[uuid.UUID, ...]
    ) -> int:
        """How many of ``collection_ids`` exist in ``namespace_id``."""
        stmt = select(func.count(Collection.id)).where(
            Collection.namespace_id == namespace_id, Collection.id.in_(collection_ids)
        )
        return int((await session.execute(stmt)).scalar_one())

    async def has_indexed_documents(
        self, session: AsyncSession, namespace_id: uuid.UUID, collection_ids: tuple[uuid.UUID, ...]
    ) -> bool:
        """Whether any document in ``collection_ids`` of ``namespace_id`` has been indexed.

        Readiness only: whether the document's served chunks match a scope's model or path is
        a retrieval result, not readiness.
        """
        stmt = select(
            select(Document.id)
            .where(
                Document.namespace_id == namespace_id,
                Document.collection_id.in_(collection_ids),
                Document.indexed_content_hash.is_not(None),
            )
            .exists()
        )
        return bool((await session.execute(stmt)).scalar_one())

    async def served_totals(self, session: AsyncSession, scope: RetrievalScope) -> ServedTotals:
        """Chunk and token totals of everything ``scope`` serves, without loading any text."""
        stmt = (
            select(func.count(Chunk.id), func.coalesce(func.sum(Chunk.token_count), 0))
            .join(Document, _served_join())
            .where(*_scope_filters(scope))
        )
        count, tokens = (await session.execute(stmt)).one()
        return ServedTotals(chunk_count=int(count), token_count=int(tokens))

    async def list_served(
        self, session: AsyncSession, scope: RetrievalScope
    ) -> list[tuple[RetrievedChunk, list[dict[str, Any]]]]:
        """Every served chunk in scope with its document's path segments, in no set order.

        Ordering is the strategy's job (it needs the segments' ``sort_order``).
        """
        stmt = select(*_CHUNK_COLUMNS).join(Document, _served_join()).where(*_scope_filters(scope))
        return [(_retrieved(row), row.path) for row in await session.execute(stmt)]

    async def chunks_by_ids(
        self, session: AsyncSession, scope: RetrievalScope, chunk_ids: Sequence[uuid.UUID]
    ) -> ChunksByIds:
        """The served chunks among ``chunk_ids``, with their canonical topic IDs (spec §6.8).

        One statement: namespace, allow-list, active model, path prefix, and served version
        filter the chunks, and a correlated subquery collects each chunk's live topics inside
        the allow-list. Results keep the requested order with duplicates removed; every ID the
        scope does not serve, for whatever reason, is listed in ``missing`` and nothing else.
        """
        requested = tuple(dict.fromkeys(chunk_ids))
        if not requested:
            return ChunksByIds(chunks=(), missing=())
        stmt = (
            select(*_CHUNK_COLUMNS, _linked_topic_ids(scope).label("topic_ids"))
            .join(Document, _served_join())
            .where(*_scope_filters(scope), Chunk.id.in_(requested))
        )
        found = {
            row.id: ServedChunk(chunk=_retrieved(row), topic_ids=tuple(row.topic_ids or ()))
            for row in await session.execute(stmt)
        }
        return ChunksByIds(
            chunks=tuple(found[i] for i in requested if i in found),
            missing=tuple(i for i in requested if i not in found),
        )


_CHUNK_COLUMNS = (
    Chunk.id,
    Chunk.collection_id,
    Chunk.document_id,
    Document.external_key,
    Chunk.ordinal,
    Chunk.text,
    Chunk.token_count,
    Chunk.heading_trail,
    Chunk.page_start,
    Chunk.page_end,
    Document.path,
)


def _retrieved(row: Any) -> RetrievedChunk:  # noqa: ANN401  # SQLAlchemy Row, read by name
    return RetrievedChunk(
        chunk_id=row.id,
        collection_id=row.collection_id,
        document_id=row.document_id,
        document_key=row.external_key,
        ordinal=row.ordinal,
        text=row.text,
        token_count=row.token_count,
        heading_trail=tuple(row.heading_trail),
        path_keys=tuple(str(segment.get("key", "")) for segment in row.path),
        page_start=row.page_start,
        page_end=row.page_end,
    )


def _linked_topic_ids(scope: RetrievalScope) -> ScalarSelect[Any]:
    """Live topics in the allow-list linked to the outer ``chunk`` row, heaviest link first.

    Links reference ``topic`` rows, which are always canonical (merged-away topics survive
    only as aliases), so no alias lookup is needed. NULL when the chunk has no such link.
    """
    ordered = aggregate_order_by(TopicChunk.topic_id, TopicChunk.weight.desc(), TopicChunk.topic_id)
    return (
        select(func.array_agg(ordered))
        .select_from(TopicChunk)
        .join(
            Topic,
            (Topic.namespace_id == TopicChunk.namespace_id) & (Topic.id == TopicChunk.topic_id),
        )
        .where(
            TopicChunk.namespace_id == scope.namespace_id,
            TopicChunk.chunk_id == Chunk.id,
            Topic.namespace_id == scope.namespace_id,
            Topic.collection_id.in_(scope.collection_ids),
            Topic.document_count > 0,
        )
        .correlate(Chunk)
        .scalar_subquery()
    )


def _served_join() -> ColumnElement[bool]:
    return (
        (Document.namespace_id == Chunk.namespace_id)
        & (Document.id == Chunk.document_id)
        & (Document.indexed_content_hash == Chunk.content_hash)
    )


def _scope_filters(scope: RetrievalScope) -> list[ColumnElement[bool]]:
    filters = [
        Chunk.namespace_id == scope.namespace_id,
        Document.namespace_id == scope.namespace_id,
        Chunk.collection_id.in_(scope.collection_ids),
        Chunk.embedding_model == scope.embedding_model,
    ]
    filters.extend(
        Document.path[index]["key"].astext == key for index, key in enumerate(scope.path_prefix)
    )
    return filters
