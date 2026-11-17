"""Coverage and targeted measurements over one indexed golden collection.

Each strategy call runs in its own namespace-scoped unit of work, like a job step, and goes
through the engine's real retrievers (``qumind.core.retrieval``) with the engine's defaults.

* **Coverage** at a budget: one call, scored by ``group_evenness`` of the returned tokens,
  next to a path-order reference (chunks in reading order until the budget is full, which is
  what a strategy that ignores structure would send). Then a **series** of calls, each passing
  the topics the earlier calls used as ``recent_topic_ids`` (what a client does across jobs).
  The series is as long as the fewest calls that could reach every group at that budget
  (``groups / (budget // min_group_tokens)``, rounded up), so ``series_group_recall`` is 1.0
  only if rotation works (spec §6.6: evenness holds across a series of jobs).
* **Targeted** at a budget: per concept, the topic a client would pick (``best_match`` of
  topic chunks against the chunks carrying the concept), then evidence recall and precision
  of what ``targeted`` returns for that topic alone.
"""

import math
import time
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from evals.golden import GoldenCollection
from evals.metrics import contains_phrase, normalized_words, rate
from evals.retrieval_metrics import best_match, evidence_recall, group_evenness
from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.retrieval.budget import TokenBudget
from qumind.core.retrieval.coverage import DEFAULT_MIN_GROUP_TOKENS, CoverageRetriever
from qumind.core.retrieval.coverage_repo import ChunkCandidate, TopicLink
from qumind.core.retrieval.schemas import RetrievalScope, RetrievedChunk, RetrievedContext
from qumind.core.retrieval.targeted import TargetedRetriever

_MS_PER_SECOND = 1000


@dataclass(frozen=True, slots=True)
class IndexedCollection:
    """A golden collection after indexing: what was served, and how it maps to concepts."""

    golden: GoldenCollection
    scope: RetrievalScope
    candidates: tuple[ChunkCandidate, ...]
    chunks: Mapping[uuid.UUID, RetrievedChunk]
    links: tuple[TopicLink, ...]
    topic_labels: Mapping[uuid.UUID, str]
    chunk_concepts: Mapping[uuid.UUID, frozenset[str]]

    def reachable_evidence(self, phrases: Sequence[str]) -> tuple[str, ...]:
        """Phrases some served chunk contains (one split by a chunk boundary is not)."""
        texts = [normalized_words(chunk.text) for chunk in self.chunks.values()]
        return tuple(
            phrase
            for phrase in phrases
            if any(contains_phrase(words, normalized_words(phrase)) for words in texts)
        )


@dataclass(frozen=True, slots=True)
class CoverageResult:
    evenness: float
    reference_evenness: float
    series_evenness: float
    series_group_recall: float
    budget_utilization: float
    latency_ms: float


@dataclass(frozen=True, slots=True)
class TargetedResult:
    recall: float
    precision: float
    unmatched_rate: float
    latency_ms: float


def _tokens_by_group(chunks: Sequence[RetrievedChunk]) -> Counter[str]:
    totals: Counter[str] = Counter()
    for chunk in chunks:
        totals[chunk.path_keys[0] if chunk.path_keys else ""] += chunk.token_count
    return totals


def path_order_reference(candidates: Sequence[ChunkCandidate], budget: int) -> Counter[str]:
    """Tokens per group if chunks were taken in reading order while they fit the budget."""
    totals: Counter[str] = Counter()
    left = budget
    ordered = sorted(candidates, key=lambda c: (c.path, c.document_key, c.ordinal))
    for candidate in ordered:
        if candidate.token_count <= left:
            totals[candidate.path[0][1] if candidate.path else ""] += candidate.token_count
            left -= candidate.token_count
    return totals


def series_length(group_count: int, budget: int) -> int:
    groups_per_call = max(1, budget // DEFAULT_MIN_GROUP_TOKENS)
    return max(1, math.ceil(group_count / groups_per_call))


async def _coverage_call(
    db: Database, scope: RetrievalScope, budget: int, recent: frozenset[uuid.UUID]
) -> tuple[RetrievedContext, float]:
    started = time.perf_counter()
    async with db.unit_of_work(RlsContext(namespace_id=scope.namespace_id)) as session:
        context = await CoverageRetriever().retrieve(
            session, scope, TokenBudget(budget), recent_topic_ids=recent
        )
    return context, (time.perf_counter() - started) * _MS_PER_SECOND


async def measure_coverage(db: Database, indexed: IndexedCollection, budget: int) -> CoverageResult:
    groups = indexed.golden.group_keys
    first, first_ms = await _coverage_call(db, indexed.scope, budget, frozenset())
    totals = _tokens_by_group(first.chunks)
    recent: set[uuid.UUID] = set()
    latencies = [first_ms]
    context = first
    for call in range(series_length(len(groups), budget)):
        if call > 0:
            context, elapsed = await _coverage_call(db, indexed.scope, budget, frozenset(recent))
            latencies.append(elapsed)
            totals += _tokens_by_group(context.chunks)
        used = {chunk.chunk_id for chunk in context.chunks}
        recent |= {link.topic_id for link in indexed.links if link.chunk_id in used}
    return CoverageResult(
        evenness=group_evenness(_tokens_by_group(first.chunks), groups),
        reference_evenness=group_evenness(path_order_reference(indexed.candidates, budget), groups),
        series_evenness=group_evenness(totals, groups),
        series_group_recall=sum(totals[g] > 0 for g in groups) / len(groups),
        budget_utilization=first.metadata.token_count / budget,
        latency_ms=sum(latencies) / len(latencies),
    )


def _topic_clusters(indexed: IndexedCollection) -> dict[str, frozenset[uuid.UUID]]:
    """Linked chunks per topic, keyed ``label|id`` so ties break on the label first."""
    members: dict[uuid.UUID, set[uuid.UUID]] = {}
    for link in indexed.links:
        members.setdefault(link.topic_id, set()).add(link.chunk_id)
    return {
        f"{indexed.topic_labels.get(topic_id, '')}|{topic_id}": frozenset(chunk_ids)
        for topic_id, chunk_ids in members.items()
    }


async def measure_targeted(
    db: Database, indexed: IndexedCollection, retriever: TargetedRetriever, budget: int
) -> TargetedResult:
    clusters = {key: frozenset(map(str, ids)) for key, ids in _topic_clusters(indexed).items()}
    recalls: list[float] = []
    precisions: list[float] = []
    latencies: list[float] = []
    unmatched = 0
    for concept in indexed.golden.concepts:
        reachable = indexed.reachable_evidence(concept.evidence)
        if not reachable:
            continue  # a chunking loss, reported by retrieval.evidence_reachability
        carrying = frozenset(
            str(cid) for cid, ids in indexed.chunk_concepts.items() if concept.id in ids
        )
        key = best_match(clusters, carrying)
        if key is None:
            unmatched += 1
            recalls.append(0.0)
            precisions.append(0.0)
            continue
        topic_id = uuid.UUID(key.rsplit("|", 1)[1])
        started = time.perf_counter()
        async with db.unit_of_work(RlsContext(namespace_id=indexed.scope.namespace_id)) as session:
            context = await retriever.retrieve(
                session, indexed.scope, [topic_id], TokenBudget(budget)
            )
        latencies.append((time.perf_counter() - started) * _MS_PER_SECOND)
        recalls.append(evidence_recall([c.text for c in context.chunks], reachable))
        relevant = sum(concept.id in indexed.chunk_concepts[c.chunk_id] for c in context.chunks)
        precisions.append(rate(relevant, len(context.chunks), empty=0.0))
    measured = len(recalls)
    return TargetedResult(
        recall=rate_of(recalls),
        precision=rate_of(precisions),
        unmatched_rate=rate(unmatched, measured, empty=0.0),
        latency_ms=rate_of(latencies),
    )


def rate_of(values: Sequence[float]) -> float:
    """Mean, or 0.0 when nothing was measured."""
    return math.fsum(values) / len(values) if values else 0.0
