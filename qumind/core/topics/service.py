"""Collection-level topic merge, aliases, and resolution (spec §6.5 step 5, plan P1-33, B20).

Two steps, so no transaction is open during a model call:

1. ``embed_topics`` (no transaction): embed each extracted topic's ``label`` and
   ``description`` with the ``embedder`` role, in one metered call.
2. ``TopicService.merge_document_topics`` (inside the caller's transaction, which for indexing
   is the swap that inserted the document's new chunks, P1-34): take the per-collection
   advisory lock, drop the document's previous links, then for each candidate find the
   canonical topics of the same collection and embedding model within the threshold.

   * None: a new canonical topic.
   * Some: the **survivor** is the most established match (most documents, then oldest, then
     lowest ID), so the IDs clients already hold change as little as possible. Other matches
     that are also within the threshold of the survivor itself are duplicates (left by a
     stricter threshold, or by an embedding-model rollout) and are **folded** into it.
     Matches that only resemble the candidate are left alone: single-linkage chaining would
     slowly merge distinct concepts.

   The candidate's chunks are linked to its canonical topic, and ``document_count`` is
   recomputed for every topic the document linked before or links now.

Folding a topic (also ``merge_topics``) moves its links to the target, repoints the aliases
that named it (so alias chains collapse and resolution is one lookup), records its own alias,
and deletes it. Merged-away IDs stay resolvable through ``resolve_topic_ids``; topics at
``document_count = 0`` are kept, since clients may hold their IDs (A12 hides them).

Logs carry IDs and counts only, never labels or descriptions (they come from documents).
"""

import uuid
from collections.abc import Mapping, Sequence
from types import MappingProxyType

from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.config import TopicSettings
from qumind.core.llm.usage import UsageRecorder
from qumind.core.observability import get_logger
from qumind.core.topics.errors import InvalidTopicMerge, TopicNotFound
from qumind.core.topics.protocols import TopicEmbedder, TopicStore
from qumind.core.topics.repo import TopicRepo
from qumind.core.topics.schemas import (
    EmbeddedTopics,
    ExtractedTopic,
    TopicCandidate,
    TopicMatch,
    TopicMergeResult,
    TopicResolution,
)

__all__ = [
    "TopicEmbedder",
    "TopicService",
    "TopicStore",
    "choose_survivor",
    "embed_topics",
    "topic_embedding_text",
]

_log = get_logger(__name__)


def topic_embedding_text(label: str, description: str) -> str:
    """What a topic is embedded as: its label, then its description on the next line."""
    return f"{label}\n{description}"


async def embed_topics(
    topics: Sequence[ExtractedTopic], embedder: TopicEmbedder, *, recorder: UsageRecorder
) -> EmbeddedTopics:
    """Embed a document's topics in input order (one metered call; none for no topics).

    Call outside any transaction. Every candidate gets the same ``embedding_model``.
    """
    if not topics:
        return EmbeddedTopics(embedding_model="", topics=())
    texts = [topic_embedding_text(t.label, t.description) for t in topics]
    embeddings = await embedder.embed(texts, recorder=recorder)
    return EmbeddedTopics(
        embedding_model=embeddings.model,
        topics=tuple(
            TopicCandidate(
                label=topic.label,
                description=topic.description,
                embedding=vector,
                chunk_ordinals=topic.chunk_ordinals,
            )
            for topic, vector in zip(topics, embeddings.vectors, strict=True)
        ),
    )


def choose_survivor(matches: Sequence[TopicMatch]) -> uuid.UUID:
    """The most established match: most documents, then oldest, then lowest ID."""
    if not matches:
        raise ValueError("choose_survivor needs at least one match, got no matches")
    best = min(matches, key=lambda m: (-m.document_count, m.created_at, m.topic_id))
    return best.topic_id


class TopicService:
    def __init__(self, settings: TopicSettings, *, repo: TopicStore | None = None) -> None:
        self._max_distance = 1.0 - settings.merge_similarity_threshold
        self._repo: TopicStore = repo or TopicRepo()

    async def merge_document_topics(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        *,
        collection_id: uuid.UUID,
        document_id: uuid.UUID,
        topics: EmbeddedTopics,
        chunk_ids: Mapping[int, uuid.UUID],
    ) -> TopicMergeResult:
        """Replace the document's topic links with ``topics`` (see module doc).

        ``chunk_ids`` maps chunk ordinal to the ID of the document's chunk of the version
        being indexed; every cited ordinal must be in it. Runs in the caller's transaction.
        """
        _require_chunk_ids(topics.topics, chunk_ids)
        repo = self._repo
        await repo.acquire_merge_lock(session, namespace_id, collection_id)
        previous = await repo.topic_ids_for_document(session, namespace_id, document_id)
        await repo.delete_document_links(session, namespace_id, document_id)
        assigned: list[uuid.UUID] = []
        created = folded = 0
        for candidate in topics.topics:
            topic_id, is_new, fold_count = await self._place(
                session, namespace_id, collection_id, topics.embedding_model, candidate
            )
            ordinals = sorted(set(candidate.chunk_ordinals))
            await repo.link_chunks(
                session, namespace_id, topic_id, [chunk_ids[o] for o in ordinals]
            )
            assigned.append(topic_id)
            created += 1 if is_new else 0
            folded += fold_count
        await repo.refresh_document_counts(session, namespace_id, [*previous, *assigned])
        result = TopicMergeResult(
            topic_ids=tuple(assigned),
            created_count=created,
            linked_count=len(assigned) - created,
            folded_count=folded,
        )
        _log.info(
            "document_topics_merged",
            namespace_id=str(namespace_id),
            collection_id=str(collection_id),
            document_id=str(document_id),
            candidate_count=len(assigned),
            created_count=result.created_count,
            linked_count=result.linked_count,
            folded_count=result.folded_count,
        )
        return result

    async def detach_document(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        *,
        collection_id: uuid.UUID,
        document_id: uuid.UUID,
    ) -> int:
        """Remove the document's topic links and recount their topics (before a document is
        deleted). Topics left at 0 documents are kept. Returns the number of topics affected.
        """
        await self._repo.acquire_merge_lock(session, namespace_id, collection_id)
        previous = await self._repo.topic_ids_for_document(session, namespace_id, document_id)
        await self._repo.delete_document_links(session, namespace_id, document_id)
        await self._repo.refresh_document_counts(session, namespace_id, previous)
        return len(previous)

    async def merge_topics(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        *,
        source_topic_id: uuid.UUID,
        target_topic_id: uuid.UUID,
    ) -> None:
        """Merge one canonical topic into another of the same collection and model.

        ``source_topic_id`` becomes an alias of ``target_topic_id``, and so does every alias
        that named it. Raises ``TopicNotFound`` or ``InvalidTopicMerge``.
        """
        if source_topic_id == target_topic_id:
            raise InvalidTopicMerge(reason="same_topic")
        source = await self._repo.get(session, namespace_id, source_topic_id)
        if source is None:
            raise TopicNotFound
        await self._repo.acquire_merge_lock(session, namespace_id, source.collection_id)
        source = await self._repo.get(session, namespace_id, source_topic_id)
        target = await self._repo.get(session, namespace_id, target_topic_id)
        if source is None or target is None:
            raise TopicNotFound
        if source.collection_id != target.collection_id:
            raise InvalidTopicMerge(reason="different_collection")
        if source.embedding_model != target.embedding_model:
            raise InvalidTopicMerge(reason="different_embedding_model")
        await self._fold(session, namespace_id, source_topic_id, target_topic_id)
        await self._repo.refresh_document_counts(session, namespace_id, [target_topic_id])

    async def resolve_topic_ids(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        topic_ids: Sequence[uuid.UUID],
        *,
        collection_ids: Sequence[uuid.UUID],
    ) -> TopicResolution:
        """Map requested IDs (canonical or merged-away) to canonical IDs in ``collection_ids``.

        ``collection_ids`` is the caller's allow-list and is never widened: a topic outside
        it is reported as unknown, exactly like one from another namespace.
        """
        requested = list(dict.fromkeys(topic_ids))
        rows = await self._repo.resolve(
            session, namespace_id, requested, collection_ids=collection_ids
        )
        found = {row.requested_id: row for row in rows}
        canonical = {tid: found[tid].canonical_id for tid in requested if tid in found}
        return TopicResolution(
            canonical_ids=MappingProxyType(canonical),
            unknown_ids=tuple(tid for tid in requested if tid not in found),
            orphaned_ids=frozenset(row.canonical_id for row in rows if row.document_count == 0),
        )

    async def _place(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        collection_id: uuid.UUID,
        embedding_model: str,
        candidate: TopicCandidate,
    ) -> tuple[uuid.UUID, bool, int]:
        """The candidate's canonical topic: ``(topic_id, is_new, folded_count)``."""
        matches = await self._repo.find_within_distance(
            session,
            namespace_id,
            collection_id=collection_id,
            embedding_model=embedding_model,
            embedding=candidate.embedding,
            max_distance=self._max_distance,
        )
        if not matches:
            topic_id = await self._repo.insert(
                session,
                namespace_id,
                collection_id=collection_id,
                label=candidate.label,
                description=candidate.description,
                embedding=candidate.embedding,
                embedding_model=embedding_model,
            )
            return topic_id, True, 0
        survivor = choose_survivor(matches)
        duplicates = await self._repo.within_distance_of_topic(
            session,
            namespace_id,
            survivor,
            among=[m.topic_id for m in matches if m.topic_id != survivor],
            max_distance=self._max_distance,
        )
        for duplicate in duplicates:
            await self._fold(session, namespace_id, duplicate, survivor)
        return survivor, False, len(duplicates)

    async def _fold(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        source_topic_id: uuid.UUID,
        target_topic_id: uuid.UUID,
    ) -> None:
        """Merge ``source`` into ``target``. The caller holds the collection lock and
        recounts ``target`` afterwards. Order matters: aliases are repointed before the delete,
        which would otherwise cascade them away.
        """
        repo = self._repo
        moved = await repo.chunk_ids_for_topic(session, namespace_id, source_topic_id)
        await repo.link_chunks(session, namespace_id, target_topic_id, moved)
        await repo.repoint_aliases(
            session, namespace_id, from_topic_id=source_topic_id, to_topic_id=target_topic_id
        )
        await repo.insert_alias(
            session, namespace_id, old_topic_id=source_topic_id, canonical_topic_id=target_topic_id
        )
        await repo.delete(session, namespace_id, source_topic_id)
        _log.info(
            "topic_merged",
            namespace_id=str(namespace_id),
            source_topic_id=str(source_topic_id),
            target_topic_id=str(target_topic_id),
            moved_link_count=len(moved),
        )


def _require_chunk_ids(
    candidates: Sequence[TopicCandidate], chunk_ids: Mapping[int, uuid.UUID]
) -> None:
    missing = sorted({o for c in candidates for o in c.chunk_ordinals} - chunk_ids.keys())
    if missing:
        msg = f"chunk ordinals without a chunk id: {missing}"
        raise ValueError(msg)
