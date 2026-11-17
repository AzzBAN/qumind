"""Data access for ``targeted`` retrieval: linked chunks and vector neighbours of a topic.

Every statement filters ``namespace_id``, the collection allow-list, the active
``embedding_model`` and the served version in the statement itself (never on the result), in
addition to RLS. The neighbour query reads the topic's vector in a scalar subquery, so no
embedding crosses the wire, and orders by ``chunk.embedding <=> topic.embedding`` with a
``LIMIT`` so the HNSW index serves it. ``hnsw.iterative_scan = relaxed_order`` (B19, pgvector
>= 0.8) keeps the index scan going until the filters have yielded ``LIMIT`` rows, instead of
returning fewer rows than asked; the caller re-orders the relaxed result.
"""

import uuid
from dataclasses import dataclass
from typing import Any, cast

from sqlalchemy import ColumnElement, Select, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.documents.models import Chunk, Document
from qumind.core.retrieval.repo import _scope_filters, _served_join
from qumind.core.retrieval.schemas import RetrievalScope, RetrievedChunk
from qumind.core.topics.models import Topic, TopicChunk
from qumind.core.topics.vectors import cosine_distance

__all__ = ["RankedChunk", "TargetedRepo", "nearest_statement"]

_ITERATIVE_SCAN = "relaxed_order"


@dataclass(frozen=True, slots=True)
class RankedChunk:
    """A chunk with its document's path segments and why it ranked (lower is better)."""

    chunk: RetrievedChunk
    path: list[dict[str, Any]]
    distance: float | None = None  # cosine distance to the topic, for neighbours
    weight: float | None = None  # link weight, for linked chunks


class TargetedRepo:
    async def searchable_topic_ids(
        self, session: AsyncSession, scope: RetrievalScope, topic_ids: tuple[uuid.UUID, ...]
    ) -> list[uuid.UUID]:
        """Topics in the allow-list embedded with the active model, by ID.

        A topic embedded with another model cannot seed a similarity search: vectors of
        different models are never compared.
        """
        stmt = (
            select(Topic.id)
            .where(
                Topic.namespace_id == scope.namespace_id,
                Topic.id.in_(topic_ids),
                Topic.collection_id.in_(scope.collection_ids),
                Topic.embedding_model == scope.embedding_model,
            )
            .order_by(Topic.id)
        )
        return list((await session.execute(stmt)).scalars())

    async def linked_chunks(
        self, session: AsyncSession, scope: RetrievalScope, topic_id: uuid.UUID, *, limit: int
    ) -> list[RankedChunk]:
        """Served chunks linked to the topic, heaviest link first (ties by chunk ID)."""
        stmt = (
            _chunk_select(TopicChunk.weight.label("weight"))
            .join(
                TopicChunk,
                (TopicChunk.namespace_id == Chunk.namespace_id) & (TopicChunk.chunk_id == Chunk.id),
            )
            .where(
                *_scope_filters(scope),
                TopicChunk.namespace_id == scope.namespace_id,
                TopicChunk.topic_id == topic_id,
            )
            .order_by(TopicChunk.weight.desc(), Chunk.id)
            .limit(limit)
        )
        return [_ranked(row) for row in await session.execute(stmt)]

    async def nearest_chunks(  # one knob per statement parameter; callers pass them by name
        self,
        session: AsyncSession,
        scope: RetrievalScope,
        topic_id: uuid.UUID,
        *,
        limit: int,
        max_distance: float,
        ef_search: int | None = None,
        max_scan_tuples: int | None = None,
    ) -> list[RankedChunk]:
        """Served chunks within ``max_distance`` of the topic's vector, nearest first.

        Expects ``topic_id`` from ``searchable_topic_ids``; any other topic yields no rows.
        """
        await _enable_iterative_scan(session, ef_search, max_scan_tuples)
        stmt = nearest_statement(scope, topic_id, limit=limit, max_distance=max_distance)
        return [_ranked(row) for row in await session.execute(stmt)]


def nearest_statement(
    scope: RetrievalScope, topic_id: uuid.UUID, *, limit: int, max_distance: float
) -> Select[tuple[Any, ...]]:
    """The neighbour query; public so tests can ``EXPLAIN`` exactly what runs."""
    topic_vector = (
        select(Topic.embedding)
        .where(
            Topic.namespace_id == scope.namespace_id,
            Topic.id == topic_id,
            Topic.collection_id.in_(scope.collection_ids),
            Topic.embedding_model == scope.embedding_model,
        )
        .scalar_subquery()
    )
    distance = cosine_distance(Chunk.embedding, topic_vector)
    return (
        _chunk_select(distance.label("distance"))
        .where(*_scope_filters(scope), distance <= max_distance)
        .order_by(distance)
        .limit(limit)
    )


async def _enable_iterative_scan(
    session: AsyncSession, ef_search: int | None, max_scan_tuples: int | None
) -> None:
    """Transaction-local pgvector settings (``set_config`` takes bind parameters)."""
    settings = {"hnsw.iterative_scan": _ITERATIVE_SCAN}
    if ef_search is not None:
        settings["hnsw.ef_search"] = str(int(ef_search))
    if max_scan_tuples is not None:
        settings["hnsw.max_scan_tuples"] = str(int(max_scan_tuples))
    for name, value in settings.items():
        await session.execute(
            text("SELECT set_config(:name, :value, true)"), {"name": name, "value": value}
        )


def _chunk_select(rank: ColumnElement[Any]) -> Select[tuple[Any, ...]]:
    stmt = (
        select(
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
            rank,
        )
        .select_from(Chunk)
        .join(Document, _served_join())
    )
    return cast("Select[tuple[Any, ...]]", stmt)  # columns vary by caller; rows are read by name


def _ranked(row: Any) -> RankedChunk:  # noqa: ANN401  # SQLAlchemy Row, untyped columns
    chunk = RetrievedChunk(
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
    ranked_by_distance = hasattr(row, "distance")
    return RankedChunk(
        chunk=chunk,
        path=row.path,
        distance=row.distance if ranked_by_distance else None,
        weight=None if ranked_by_distance else row.weight,
    )
