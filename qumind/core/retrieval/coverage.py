"""``coverage``: represent every top-level path group within a token budget (spec §6.6, A13).

For a scope too large for ``full_scope``. The budget is split across top-level path groups in
proportion to their size, with a minimum per group. Within a group, topics not in
``recent_topic_ids`` come first (then recent ones as a fallback), each contributing its
best-weighted chunks in rounds; chunks no topic links fill what is left, in path order.

If the budget (or ``max_groups``) cannot represent every group, the groups whose topics were
used least recently are kept and the rest are reported as ``uncovered_group_keys``, so evenness
holds across a series of jobs, not inside one. Nothing is truncated silently.
"""

import uuid
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.documents.errors import CollectionNotFound
from qumind.core.retrieval.budget import TokenBudget
from qumind.core.retrieval.coverage_repo import ChunkCandidate, CoverageRepo, TopicLink
from qumind.core.retrieval.repo import RetrievalRepo
from qumind.core.retrieval.schemas import (
    RetrievalMetadata,
    RetrievalScope,
    RetrievedChunk,
    RetrievedContext,
)
from qumind.core.topics.repo import TopicRepo

__all__ = [
    "DEFAULT_MIN_GROUP_TOKENS",
    "CoverageParams",
    "CoveragePlan",
    "CoverageRetriever",
    "plan_coverage",
]

# Roughly one maximum-size chunk (800 tokens) plus slack; tuned with evals (spec §14).
DEFAULT_MIN_GROUP_TOKENS = 1_000


@dataclass(frozen=True, slots=True)
class CoverageParams:
    budget_tokens: int
    min_group_tokens: int
    recent_topic_ids: frozenset[uuid.UUID] = frozenset()
    max_groups: int | None = None  # most groups the caller can use (e.g. requested output size)

    def __post_init__(self) -> None:
        if self.budget_tokens < 1:
            msg = f"budget_tokens must be positive, got {self.budget_tokens}"
            raise ValueError(msg)
        if self.min_group_tokens < 1:
            msg = f"min_group_tokens must be positive, got {self.min_group_tokens}"
            raise ValueError(msg)
        if self.max_groups is not None and self.max_groups < 1:
            msg = f"max_groups must be positive, got {self.max_groups}"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class CoveragePlan:
    chunk_ids: tuple[uuid.UUID, ...]  # path order
    uncovered_group_keys: tuple[str, ...]  # path order


type _Order = tuple[tuple[int, str], ...]


@dataclass(frozen=True, slots=True)
class _Group:
    key: str
    order: _Order
    chunks: tuple[ChunkCandidate, ...]  # path order
    size: int


def plan_coverage(
    candidates: Sequence[ChunkCandidate], links: Sequence[TopicLink], params: CoverageParams
) -> CoveragePlan:
    """Choose chunks from ``candidates``; pure, deterministic, and within the budget."""
    groups = _groups(candidates)
    topics_by_group = _topics_by_group(groups, links)
    kept = _kept_groups(groups, topics_by_group, params)
    allocation = _allocate(kept, params)
    chosen: list[ChunkCandidate] = []
    uncovered = [g for g in groups if g not in kept]
    for group in kept:
        picked = _pick(group, topics_by_group.get(group.key, {}), allocation[group.key], params)
        if picked:
            chosen.extend(picked)
        else:
            uncovered.append(group)
    return CoveragePlan(
        chunk_ids=tuple(c.chunk_id for c in sorted(chosen, key=_chunk_order)),
        uncovered_group_keys=tuple(g.key for g in sorted(uncovered, key=lambda g: g.order)),
    )


class CoverageRetriever:
    def __init__(
        self,
        repo: CoverageRepo | None = None,
        *,
        min_group_tokens: int = DEFAULT_MIN_GROUP_TOKENS,
    ) -> None:
        self._repo = repo or CoverageRepo()
        self._base = RetrievalRepo()
        self._topics = TopicRepo()
        self._min_group_tokens = min_group_tokens

    async def retrieve(
        self,
        session: AsyncSession,
        scope: RetrievalScope,
        budget: TokenBudget,
        *,
        recent_topic_ids: Iterable[uuid.UUID] = (),
        max_groups: int | None = None,
    ) -> RetrievedContext:
        """Chunks representing as many top-level groups as fit, or ``CollectionNotFound``.

        ``recent_topic_ids`` may hold canonical or merged-away IDs; IDs outside the scope are
        ignored. Reads only ``scope`` (never widened).
        """
        found = await self._base.count_collections(
            session, scope.namespace_id, scope.collection_ids
        )
        if found != len(scope.collection_ids):
            raise CollectionNotFound
        recent = await self._canonical(session, scope, recent_topic_ids)
        candidates = await self._repo.list_candidates(session, scope)
        links = await self._repo.list_topic_links(session, scope)
        params = CoverageParams(
            budget_tokens=budget.max_tokens,
            min_group_tokens=self._min_group_tokens,
            recent_topic_ids=recent,
            max_groups=max_groups,
        )
        plan = plan_coverage(candidates, links, params)
        loaded = await self._repo.load_chunks(session, scope, plan.chunk_ids)
        chunks = _in_scope_order(loaded, candidates, scope)
        total = sum(chunk.token_count for chunk in chunks)
        return RetrievedContext(
            chunks=chunks,
            metadata=RetrievalMetadata(
                strategy="coverage",
                chunk_count=len(chunks),
                token_count=total,
                uncovered_group_keys=plan.uncovered_group_keys,
            ),
        )

    async def _canonical(
        self, session: AsyncSession, scope: RetrievalScope, topic_ids: Iterable[uuid.UUID]
    ) -> frozenset[uuid.UUID]:
        requested = list(dict.fromkeys(topic_ids))
        rows = await self._topics.resolve(
            session, scope.namespace_id, requested, collection_ids=scope.collection_ids
        )
        return frozenset(row.canonical_id for row in rows)


def _groups(candidates: Sequence[ChunkCandidate]) -> list[_Group]:
    by_key: dict[str, list[ChunkCandidate]] = defaultdict(list)
    for candidate in candidates:
        by_key[_group_key(candidate)].append(candidate)
    groups = [
        _Group(
            key=key,
            order=min(c.path[:1] for c in chunks),
            chunks=tuple(sorted(chunks, key=_chunk_order)),
            size=sum(c.token_count for c in chunks),
        )
        for key, chunks in by_key.items()
    ]
    return sorted(groups, key=lambda g: (g.order, g.key))


def _group_key(candidate: ChunkCandidate) -> str:
    return candidate.path[0][1] if candidate.path else ""


def _chunk_order(candidate: ChunkCandidate) -> tuple[_Order, str, int, str]:
    return (candidate.path, candidate.document_key, candidate.ordinal, str(candidate.chunk_id))


def _topics_by_group(
    groups: Sequence[_Group], links: Sequence[TopicLink]
) -> dict[str, dict[uuid.UUID, list[TopicLink]]]:
    group_of = {c.chunk_id: g.key for g in groups for c in g.chunks}
    result: dict[str, dict[uuid.UUID, list[TopicLink]]] = defaultdict(lambda: defaultdict(list))
    for link in links:
        key = group_of.get(link.chunk_id)
        if key is not None:
            result[key][link.topic_id].append(link)
    return result


def _kept_groups(
    groups: Sequence[_Group],
    topics_by_group: dict[str, dict[uuid.UUID, list[TopicLink]]],
    params: CoverageParams,
) -> list[_Group]:
    """The groups to represent, in path order; the least recently used ones if not all fit."""
    limit = max(1, params.budget_tokens // params.min_group_tokens)
    if params.max_groups is not None:
        limit = min(limit, params.max_groups)
    if len(groups) <= limit:
        return list(groups)

    def staleness(group: _Group) -> float:
        topic_ids = topics_by_group.get(group.key, {})
        if not topic_ids:
            return 0.0
        return sum(t in params.recent_topic_ids for t in topic_ids) / len(topic_ids)

    ranked = sorted(groups, key=lambda g: (staleness(g), g.order, g.key))
    return sorted(ranked[:limit], key=lambda g: (g.order, g.key))


def _allocate(groups: Sequence[_Group], params: CoverageParams) -> dict[str, int]:
    """Token allocation per group: a minimum each, the rest in proportion to size."""
    if not groups:
        return {}
    floor = params.budget_tokens // len(groups)
    alloc = {g.key: min(g.size, params.min_group_tokens, floor) for g in groups}
    remaining = params.budget_tokens - sum(alloc.values())
    while remaining > 0:
        room = {g.key: g.size - alloc[g.key] for g in groups if alloc[g.key] < g.size}
        if not room:
            break
        total_room = sum(room.values())
        granted = 0
        for key, free in room.items():
            share = min(free, remaining * free // total_room)
            alloc[key] += share
            granted += share
        if granted == 0:  # remainder smaller than the open groups: hand it out one by one
            for key in room:
                if remaining - granted <= 0:
                    break
                alloc[key] += 1
                granted += 1
        remaining -= granted
    return alloc


def _pick(
    group: _Group,
    topics: dict[uuid.UUID, list[TopicLink]],
    allocation: int,
    params: CoverageParams,
) -> list[ChunkCandidate]:
    by_id = {c.chunk_id: c for c in group.chunks}
    chosen: dict[uuid.UUID, ChunkCandidate] = {}
    left = allocation

    def best_first(links: list[TopicLink]) -> list[uuid.UUID]:
        ordered = sorted(links, key=lambda ln: (-ln.weight, _chunk_order(by_id[ln.chunk_id])))
        return [ln.chunk_id for ln in ordered]

    def total_weight(topic_id: uuid.UUID) -> float:
        return sum(ln.weight for ln in topics[topic_id])

    fresh = [t for t in topics if t not in params.recent_topic_ids]
    recent = [t for t in topics if t in params.recent_topic_ids]
    for tier in (fresh, recent):
        queues = {
            t: best_first(topics[t]) for t in sorted(tier, key=lambda t: (-total_weight(t), str(t)))
        }
        progressed = True
        while progressed:
            progressed = False
            for queue in queues.values():
                for chunk_id in queue:
                    candidate = by_id[chunk_id]
                    if chunk_id not in chosen and candidate.token_count <= left:
                        chosen[chunk_id] = candidate
                        left -= candidate.token_count
                        progressed = True
                        break
    linked = {ln.chunk_id for links in topics.values() for ln in links}
    for candidate in group.chunks:  # chunks no live topic links, in path order
        if candidate.chunk_id not in linked and candidate.token_count <= left:
            chosen[candidate.chunk_id] = candidate
            left -= candidate.token_count
    return list(chosen.values())


def _in_scope_order(
    loaded: Sequence[RetrievedChunk], candidates: Sequence[ChunkCandidate], scope: RetrievalScope
) -> tuple[RetrievedChunk, ...]:
    """Same reading order as ``full_scope``: collection as listed, then path, key, ordinal."""
    position = {cid: i for i, cid in enumerate(scope.collection_ids)}
    by_id = {c.chunk_id: c for c in candidates}

    def key(chunk: RetrievedChunk) -> tuple[int, _Order, str, int]:
        c = by_id[chunk.chunk_id]
        return (position[c.collection_id], c.path, c.document_key, c.ordinal)

    return tuple(sorted(loaded, key=key))
