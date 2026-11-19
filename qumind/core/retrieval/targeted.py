"""``targeted``: the chunks that cover given topics (spec §6.6, A12, B19).

Each requested topic ID is resolved to its canonical topic inside the allow-list; unknown,
other-namespace, outside-allow-list and orphaned topics are dropped and reported, and a request
with nothing left fails with ``NoUsableTopics``. Per topic the candidates are its linked
chunks (heaviest link first) followed by the nearest chunks to the topic's vector within
``max_distance``. Topics take turns so none starves the others, duplicates count once, and
a chunk that does not fit what is left of the token budget is skipped (never truncated).
"""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Protocol

from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.documents.errors import CollectionNotFound
from qumind.core.observability import span
from qumind.core.retrieval.budget import TokenBudget
from qumind.core.retrieval.errors import NoUsableTopics
from qumind.core.retrieval.repo import RetrievalRepo
from qumind.core.retrieval.schemas import (
    RetrievalMetadata,
    RetrievalScope,
    RetrievedChunk,
    RetrievedContext,
    UsableTopics,
)
from qumind.core.retrieval.targeted_repo import RankedChunk, TargetedRepo
from qumind.core.topics.schemas import TopicResolution

__all__ = ["TargetedRetriever", "resolve_usable", "select_within_budget"]

DEFAULT_CHUNKS_PER_TOPIC: Final = 8
DEFAULT_MAX_DISTANCE: Final = 0.5  # cosine distance; 0 is identical, 1 is unrelated


class TopicResolver(Protocol):
    async def resolve_topic_ids(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        topic_ids: Sequence[uuid.UUID],
        *,
        collection_ids: Sequence[uuid.UUID],
    ) -> TopicResolution: ...


@dataclass(frozen=True, slots=True)
class TargetedSettings:
    chunks_per_topic: int = DEFAULT_CHUNKS_PER_TOPIC
    max_distance: float = DEFAULT_MAX_DISTANCE
    ef_search: int | None = None  # hnsw.ef_search, server default when None
    max_scan_tuples: int | None = None  # hnsw.max_scan_tuples, server default when None

    def __post_init__(self) -> None:
        if self.chunks_per_topic < 1:
            msg = f"chunks_per_topic must be positive, got {self.chunks_per_topic}"
            raise ValueError(msg)
        if not 0 < self.max_distance <= 2:  # cosine distance range
            msg = f"max_distance must be in (0, 2], got {self.max_distance}"
            raise ValueError(msg)


class TargetedRetriever:
    def __init__(
        self,
        topics: TopicResolver,
        repo: TargetedRepo | None = None,
        collections: RetrievalRepo | None = None,
        settings: TargetedSettings | None = None,
    ) -> None:
        self._topics = topics
        self._repo = repo or TargetedRepo()
        self._collections = collections or RetrievalRepo()
        self._settings = settings or TargetedSettings()

    async def retrieve(
        self,
        session: AsyncSession,
        scope: RetrievalScope,
        topic_ids: Sequence[uuid.UUID],
        budget: TokenBudget,
    ) -> RetrievedContext:
        """Chunks for ``topic_ids`` in path order; ``CollectionNotFound`` or ``NoUsableTopics``."""
        with span("retrieval.targeted", topics=len(topic_ids), budget_tokens=budget.max_tokens):
            return await self._retrieve(session, scope, topic_ids, budget)

    async def _retrieve(
        self,
        session: AsyncSession,
        scope: RetrievalScope,
        topic_ids: Sequence[uuid.UUID],
        budget: TokenBudget,
    ) -> RetrievedContext:
        usable = await resolve_usable(session, self._topics, self._collections, scope, topic_ids)
        canonical, dropped = usable.canonical, usable.dropped
        if not canonical:
            raise NoUsableTopics
        rankings = [await self._rank(session, scope, topic_id) for topic_id in canonical]
        chosen = select_within_budget(rankings, budget)
        position = {cid: i for i, cid in enumerate(scope.collection_ids)}
        chosen.sort(key=lambda ranked: _reading_order(position, ranked))
        chunks = tuple(ranked.chunk for ranked in chosen)
        return RetrievedContext(
            chunks=chunks,
            metadata=RetrievalMetadata(
                strategy="targeted",
                chunk_count=len(chunks),
                token_count=sum(chunk.token_count for chunk in chunks),
                dropped_topic_ids=dropped,
            ),
        )

    async def usable_topics(
        self, session: AsyncSession, scope: RetrievalScope, topic_ids: Sequence[uuid.UUID]
    ) -> UsableTopics:
        """Which of ``topic_ids`` ``retrieve`` would use: one resolve query, no chunks (B31).

        Never raises ``NoUsableTopics``; callers decide what an empty ``canonical`` means.
        """
        return await resolve_usable(session, self._topics, self._collections, scope, topic_ids)

    async def _rank(
        self, session: AsyncSession, scope: RetrievalScope, topic_id: uuid.UUID
    ) -> list[RankedChunk]:
        cfg = self._settings
        linked = await self._repo.linked_chunks(
            session, scope, topic_id, limit=cfg.chunks_per_topic
        )
        searchable = await self._repo.searchable_topic_ids(session, scope, (topic_id,))
        near = (
            await self._repo.nearest_chunks(
                session,
                scope,
                topic_id,
                limit=cfg.chunks_per_topic,
                max_distance=cfg.max_distance,
                ef_search=cfg.ef_search,
                max_scan_tuples=cfg.max_scan_tuples,
            )
            if searchable
            else []
        )
        # Relaxed-order iterative scans return approximately sorted rows: re-order exactly.
        near.sort(key=lambda r: (r.distance if r.distance is not None else 2.0, r.chunk.chunk_id))
        return [*linked, *near]


def select_within_budget(
    rankings: Sequence[Sequence[RankedChunk]], budget: TokenBudget
) -> list[RankedChunk]:
    """Take one candidate per ranking in turn, skipping duplicates and chunks that do not fit."""
    chosen: list[RankedChunk] = []
    seen: set[uuid.UUID] = set()
    used = 0
    for depth in range(max((len(r) for r in rankings), default=0)):
        for ranking in rankings:
            if depth >= len(ranking):
                continue
            candidate = ranking[depth]
            chunk_id = candidate.chunk.chunk_id
            if chunk_id in seen or not budget.fits(used + candidate.chunk.token_count):
                continue
            seen.add(chunk_id)
            used += candidate.chunk.token_count
            chosen.append(candidate)
    return chosen


async def resolve_usable(
    session: AsyncSession,
    topics: TopicResolver,
    collections: RetrievalRepo,
    scope: RetrievalScope,
    topic_ids: Sequence[uuid.UUID],
) -> UsableTopics:
    """The one predicate for a usable topic, shared by ``retrieve`` and ``usable_topics``.

    ``CollectionNotFound`` when a scoped collection is not in the namespace. A topic is usable
    when its alias resolves to a canonical topic inside the allow-list with ``document_count``
    above 0. The embedding-model filter is a run-time retrieval concern and stays out.
    """
    found = await collections.count_collections(session, scope.namespace_id, scope.collection_ids)
    if found != len(scope.collection_ids):
        raise CollectionNotFound
    requested = tuple(dict.fromkeys(topic_ids))
    resolution = await topics.resolve_topic_ids(
        session, scope.namespace_id, requested, collection_ids=scope.collection_ids
    )
    usable: dict[uuid.UUID, None] = {}
    dropped: list[uuid.UUID] = []
    for topic_id in requested:
        canonical_id = resolution.canonical_ids.get(topic_id)
        if canonical_id is None or canonical_id in resolution.orphaned_ids:
            dropped.append(topic_id)
        else:
            usable[canonical_id] = None
    return UsableTopics(canonical=tuple(usable), dropped=tuple(dropped))


def _reading_order(
    position: dict[uuid.UUID, int], ranked: RankedChunk
) -> tuple[int, tuple[tuple[int, str], ...], str, int]:
    chunk: RetrievedChunk = ranked.chunk
    segments = tuple((int(s.get("sort_order", 0)), str(s.get("key", ""))) for s in ranked.path)
    return (position[chunk.collection_id], segments, chunk.document_key, chunk.ordinal)
