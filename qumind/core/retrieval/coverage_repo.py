"""Read-only data access for the ``coverage`` strategy.

Same filters as ``RetrievalRepo`` (namespace, collection allow-list, active embedding model,
served version) in every statement, in addition to RLS. Planning reads lightweight candidates
without text; text is loaded only for the chunks the plan selected.
"""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.documents.models import Chunk, Document
from qumind.core.retrieval.repo import _scope_filters, _served_join
from qumind.core.retrieval.schemas import RetrievalScope, RetrievedChunk
from qumind.core.topics.models import Topic, TopicChunk

__all__ = ["ChunkCandidate", "CoverageRepo", "TopicLink"]


@dataclass(frozen=True, slots=True)
class ChunkCandidate:
    """A served chunk without its text: enough to plan with."""

    chunk_id: uuid.UUID
    collection_id: uuid.UUID
    document_key: str
    ordinal: int
    token_count: int
    path: tuple[tuple[int, str], ...]  # (sort_order, key) per segment, top level first


@dataclass(frozen=True, slots=True)
class TopicLink:
    topic_id: uuid.UUID
    chunk_id: uuid.UUID
    weight: float


class CoverageRepo:
    async def list_candidates(
        self, session: AsyncSession, scope: RetrievalScope
    ) -> list[ChunkCandidate]:
        """Every served chunk in scope, without text, in no set order."""
        stmt = (
            select(
                Chunk.id,
                Chunk.collection_id,
                Document.external_key,
                Chunk.ordinal,
                Chunk.token_count,
                Document.path,
            )
            .join(Document, _served_join())
            .where(*_scope_filters(scope))
        )
        return [
            ChunkCandidate(
                chunk_id=row.id,
                collection_id=row.collection_id,
                document_key=row.external_key,
                ordinal=row.ordinal,
                token_count=row.token_count,
                path=_segments(row.path),
            )
            for row in await session.execute(stmt)
        ]

    async def list_topic_links(
        self, session: AsyncSession, scope: RetrievalScope
    ) -> list[TopicLink]:
        """Links from live topics (``document_count > 0``) to served chunks in scope."""
        stmt = (
            select(TopicChunk.topic_id, TopicChunk.chunk_id, TopicChunk.weight)
            .join(
                Chunk,
                (Chunk.namespace_id == TopicChunk.namespace_id) & (Chunk.id == TopicChunk.chunk_id),
            )
            .join(Document, _served_join())
            .join(
                Topic,
                (Topic.namespace_id == TopicChunk.namespace_id) & (Topic.id == TopicChunk.topic_id),
            )
            .where(
                *_scope_filters(scope),
                TopicChunk.namespace_id == scope.namespace_id,
                Topic.namespace_id == scope.namespace_id,
                Topic.collection_id.in_(scope.collection_ids),
                Topic.document_count > 0,
            )
        )
        return [
            TopicLink(topic_id=row.topic_id, chunk_id=row.chunk_id, weight=row.weight)
            for row in await session.execute(stmt)
        ]

    async def load_chunks(
        self, session: AsyncSession, scope: RetrievalScope, chunk_ids: Sequence[uuid.UUID]
    ) -> list[RetrievedChunk]:
        """The text-bearing chunks for ``chunk_ids``, re-filtered by scope, in no set order."""
        if not chunk_ids:
            return []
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
            )
            .join(Document, _served_join())
            .where(*_scope_filters(scope), Chunk.id.in_(chunk_ids))
        )
        return [
            RetrievedChunk(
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
            for row in await session.execute(stmt)
        ]


def _segments(path: list[dict[str, Any]]) -> tuple[tuple[int, str], ...]:
    return tuple((int(s.get("sort_order", 0)), str(s.get("key", ""))) for s in path)
