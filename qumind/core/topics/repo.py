"""Topic, alias, and topic-chunk data access (spec §6.3, §6.5 step 5; plan P1-33).

Takes a session from the unit of work; never opens transactions. Every method names the
owning ``namespace_id`` and filters by it, in addition to RLS, on every table it touches.

Merge search is **exact**: ``find_within_distance`` filters on the cosine distance with no
``ORDER BY ... LIMIT``, so the planner never takes the approximate HNSW path, where a missed
neighbour would become a duplicate topic. A collection holds at most 10 topics per document
before merging, so the scan stays small; namespace, collection, and ``embedding_model`` are
filtered in the same statement (never post-filtered). The HNSW index serves ``targeted``
retrieval (P1-37).

Link ``weight`` is the cosine similarity between the chunk and its canonical topic, clamped
to [0, 1] and computed in SQL from the stored vectors, so weights within one topic compare
across documents. Only chunks of the topic's collection and embedding model are linked.
"""

import uuid
from collections.abc import Sequence
from typing import Final

from sqlalchemy import (
    and_,
    delete,
    distinct,
    func,
    literal,
    select,
    text,
    union_all,
    update,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased, defer

from qumind.core.documents.models import Chunk
from qumind.core.topics.models import Topic, TopicAlias, TopicChunk
from qumind.core.topics.schemas import ResolvedTopicRow, TopicMatch
from qumind.core.topics.vectors import cosine_distance, require_storable, vector_param

_MIN_WEIGHT: Final = 0.0
_MAX_WEIGHT: Final = 1.0


class TopicRepo:
    async def acquire_merge_lock(
        self, session: AsyncSession, namespace_id: uuid.UUID, collection_id: uuid.UUID
    ) -> None:
        """Transaction-scoped advisory lock serializing topic writes in one collection (B20).

        Without it, two documents indexed at once could each find no match and both create
        the same concept. Blocks until the holder's transaction ends; statements after it see
        the holder's committed topics (READ COMMITTED). Hash collisions only add waiting.
        """
        key = f"topic-merge:{namespace_id}:{collection_id}"
        await session.execute(
            text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"), {"key": key}
        )

    async def get(
        self, session: AsyncSession, namespace_id: uuid.UUID, topic_id: uuid.UUID
    ) -> Topic | None:
        """A canonical topic without its embedding (accessing it raises)."""
        stmt = (
            select(Topic)
            .options(defer(Topic.embedding, raiseload=True))
            .where(Topic.namespace_id == namespace_id, Topic.id == topic_id)
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    async def find_within_distance(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        *,
        collection_id: uuid.UUID,
        embedding_model: str,
        embedding: Sequence[float],
        max_distance: float,
    ) -> list[TopicMatch]:
        """Canonical topics of the collection and model within ``max_distance``, nearest first.

        Exact (see module doc). Ties are ordered by topic ID, so results are deterministic.
        """
        require_storable(embedding)
        distance = cosine_distance(Topic.embedding, vector_param(embedding)).label("distance")
        scoped = (
            select(Topic.id, Topic.document_count, Topic.created_at, distance)
            .where(
                Topic.namespace_id == namespace_id,
                Topic.collection_id == collection_id,
                Topic.embedding_model == embedding_model,
            )
            .subquery()
        )
        rows = await session.execute(select(scoped).where(scoped.c.distance <= max_distance))
        matches = [
            TopicMatch(
                topic_id=row.id,
                distance=row.distance,
                document_count=row.document_count,
                created_at=row.created_at,
            )
            for row in rows
        ]
        return sorted(matches, key=lambda m: (m.distance, m.topic_id))

    async def within_distance_of_topic(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        topic_id: uuid.UUID,
        *,
        among: Sequence[uuid.UUID],
        max_distance: float,
    ) -> list[uuid.UUID]:
        """Topics in ``among`` that share ``topic_id``'s collection and model and lie within
        ``max_distance`` of it, by ID. ``topic_id`` itself is never returned.
        """
        if not among:
            return []
        anchor = aliased(Topic)
        stmt = (
            select(Topic.id)
            .join(
                anchor,
                and_(
                    anchor.namespace_id == Topic.namespace_id,
                    anchor.collection_id == Topic.collection_id,
                    anchor.embedding_model == Topic.embedding_model,
                ),
            )
            .where(
                Topic.namespace_id == namespace_id,
                anchor.namespace_id == namespace_id,
                anchor.id == topic_id,
                Topic.id.in_(among),
                Topic.id != topic_id,
                cosine_distance(Topic.embedding, anchor.embedding) <= max_distance,
            )
            .order_by(Topic.id)
        )
        return list((await session.execute(stmt)).scalars())

    async def insert(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        *,
        collection_id: uuid.UUID,
        label: str,
        description: str,
        embedding: Sequence[float],
        embedding_model: str,
    ) -> uuid.UUID:
        """A new canonical topic with ``document_count`` 0 (call ``refresh_document_counts``)."""
        require_storable(embedding)
        topic_id = uuid.uuid4()
        await session.execute(
            pg_insert(Topic).values(
                id=topic_id,
                namespace_id=namespace_id,
                collection_id=collection_id,
                label=label,
                description=description,
                embedding=vector_param(embedding),
                embedding_model=embedding_model,
            )
        )
        return topic_id

    async def link_chunks(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        topic_id: uuid.UUID,
        chunk_ids: Sequence[uuid.UUID],
    ) -> int:
        """Link chunks to the topic, (re)computing each weight. Returns the rows written.

        Chunks outside the topic's namespace, collection, or embedding model are skipped.
        """
        if not chunk_ids:
            return 0
        similarity = literal(_MAX_WEIGHT) - cosine_distance(Chunk.embedding, Topic.embedding)
        weight = func.least(literal(_MAX_WEIGHT), func.greatest(literal(_MIN_WEIGHT), similarity))
        source = (
            select(Topic.id, Chunk.id, Topic.namespace_id, weight)
            .select_from(Topic)
            .join(
                Chunk,
                and_(
                    Chunk.namespace_id == Topic.namespace_id,
                    Chunk.collection_id == Topic.collection_id,
                    Chunk.embedding_model == Topic.embedding_model,
                ),
            )
            .where(
                Topic.namespace_id == namespace_id,
                Topic.id == topic_id,
                Chunk.namespace_id == namespace_id,
                Chunk.id.in_(chunk_ids),
            )
        )
        insert_links = pg_insert(TopicChunk).from_select(
            ["topic_id", "chunk_id", "namespace_id", "weight"], source
        )
        stmt = insert_links.on_conflict_do_update(
            index_elements=[TopicChunk.topic_id, TopicChunk.chunk_id],
            set_={"weight": insert_links.excluded.weight, "updated_at": func.now()},
        ).returning(TopicChunk.chunk_id)
        return len((await session.execute(stmt)).scalars().all())

    async def chunk_ids_for_topic(
        self, session: AsyncSession, namespace_id: uuid.UUID, topic_id: uuid.UUID
    ) -> list[uuid.UUID]:
        stmt = (
            select(TopicChunk.chunk_id)
            .where(TopicChunk.namespace_id == namespace_id, TopicChunk.topic_id == topic_id)
            .order_by(TopicChunk.chunk_id)
        )
        return list((await session.execute(stmt)).scalars())

    async def topic_ids_for_document(
        self, session: AsyncSession, namespace_id: uuid.UUID, document_id: uuid.UUID
    ) -> list[uuid.UUID]:
        """Topics linked to any chunk of the document (every version), by ID."""
        stmt = (
            select(TopicChunk.topic_id)
            .distinct()
            .join(
                Chunk,
                and_(
                    Chunk.namespace_id == TopicChunk.namespace_id, Chunk.id == TopicChunk.chunk_id
                ),
            )
            .where(
                TopicChunk.namespace_id == namespace_id,
                Chunk.namespace_id == namespace_id,
                Chunk.document_id == document_id,
            )
            .order_by(TopicChunk.topic_id)
        )
        return list((await session.execute(stmt)).scalars())

    async def delete_document_links(
        self, session: AsyncSession, namespace_id: uuid.UUID, document_id: uuid.UUID
    ) -> int:
        """Remove every topic link of the document's chunks (every version). Returns the count."""
        document_chunks = select(Chunk.id).where(
            Chunk.namespace_id == namespace_id, Chunk.document_id == document_id
        )
        stmt = (
            delete(TopicChunk)
            .where(
                TopicChunk.namespace_id == namespace_id,
                TopicChunk.chunk_id.in_(document_chunks),
            )
            .returning(TopicChunk.chunk_id)
        )
        return len((await session.execute(stmt)).scalars().all())

    async def refresh_document_counts(
        self, session: AsyncSession, namespace_id: uuid.UUID, topic_ids: Sequence[uuid.UUID]
    ) -> int:
        """Set ``document_count`` to the distinct documents linking each topic. Returns the
        number of topics updated (IDs of deleted topics are skipped).
        """
        if not topic_ids:
            return 0
        linked_documents = (
            select(func.count(distinct(Chunk.document_id)))
            .select_from(TopicChunk)
            .join(
                Chunk,
                and_(
                    Chunk.namespace_id == TopicChunk.namespace_id, Chunk.id == TopicChunk.chunk_id
                ),
            )
            .where(
                TopicChunk.namespace_id == namespace_id,
                Chunk.namespace_id == namespace_id,
                TopicChunk.topic_id == Topic.id,
            )
            .scalar_subquery()
        )
        stmt = (
            update(Topic)
            .where(Topic.namespace_id == namespace_id, Topic.id.in_(sorted(set(topic_ids))))
            .values(document_count=linked_documents, updated_at=func.now())
            .returning(Topic.id)
            .execution_options(synchronize_session=False)
        )
        return len((await session.execute(stmt)).scalars().all())

    async def repoint_aliases(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        *,
        from_topic_id: uuid.UUID,
        to_topic_id: uuid.UUID,
    ) -> int:
        """Move aliases of ``from_topic_id`` to ``to_topic_id`` (chain collapse). Returns the
        count. Must run before ``from_topic_id`` is deleted: deleting it cascades its aliases.
        """
        stmt = (
            update(TopicAlias)
            .where(
                TopicAlias.namespace_id == namespace_id,
                TopicAlias.canonical_topic_id == from_topic_id,
            )
            .values(canonical_topic_id=to_topic_id, updated_at=func.now())
            .returning(TopicAlias.old_topic_id)
            .execution_options(synchronize_session=False)
        )
        return len((await session.execute(stmt)).scalars().all())

    async def insert_alias(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        *,
        old_topic_id: uuid.UUID,
        canonical_topic_id: uuid.UUID,
    ) -> None:
        await session.execute(
            pg_insert(TopicAlias).values(
                old_topic_id=old_topic_id,
                namespace_id=namespace_id,
                canonical_topic_id=canonical_topic_id,
            )
        )

    async def delete(
        self, session: AsyncSession, namespace_id: uuid.UUID, topic_id: uuid.UUID
    ) -> bool:
        """Hard delete; its links and the aliases pointing at it cascade."""
        stmt = (
            delete(Topic)
            .where(Topic.namespace_id == namespace_id, Topic.id == topic_id)
            .returning(Topic.id)
        )
        return (await session.execute(stmt)).scalar_one_or_none() is not None

    async def resolve(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        topic_ids: Sequence[uuid.UUID],
        *,
        collection_ids: Sequence[uuid.UUID],
    ) -> list[ResolvedTopicRow]:
        """Canonical topic per requested ID, directly or through one alias lookup (chains are
        collapsed at merge time). Only topics in ``collection_ids`` are returned.
        """
        if not topic_ids or not collection_ids:
            return []
        direct = select(
            Topic.id.label("requested_id"), Topic.id.label("canonical_id"), Topic.document_count
        ).where(
            Topic.namespace_id == namespace_id,
            Topic.id.in_(topic_ids),
            Topic.collection_id.in_(collection_ids),
        )
        via_alias = (
            select(TopicAlias.old_topic_id, Topic.id, Topic.document_count)
            .join(
                Topic,
                and_(
                    Topic.namespace_id == TopicAlias.namespace_id,
                    Topic.id == TopicAlias.canonical_topic_id,
                ),
            )
            .where(
                TopicAlias.namespace_id == namespace_id,
                Topic.namespace_id == namespace_id,
                TopicAlias.old_topic_id.in_(topic_ids),
                Topic.collection_id.in_(collection_ids),
            )
        )
        rows = await session.execute(union_all(direct, via_alias))
        return [
            ResolvedTopicRow(
                requested_id=row.requested_id,
                canonical_id=row.canonical_id,
                document_count=row.document_count,
            )
            for row in rows
        ]
