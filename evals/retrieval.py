"""Retrieval suite part (plan P1-47): index the golden collections, then measure retrieval.

Per language: one collection in the eval namespace, indexed in process by the worker's own
handlers (``evals.stack``). Phase 1 metrics, per language (and budget where it applies):

* indexing: failed-document rate, latency per document, model tokens per document per role
  (server-measured, from ``usage_event``), the gateway's input-token estimate for attempts
  the server did not measure (reported apart, never added to the measured tokens), chunk
  count;
* topics: purity and inverse purity of topic-chunk links against gold concepts (the merge),
  canonical topics per concept;
* retrieval: evidence reachability (gold phrases intact in some chunk), coverage evenness
  (normalized entropy across top-level groups; one call, a path-order reference, and a
  ``recent_topic_ids`` series), series group recall, budget use, targeted evidence recall
  and precision at budget, unmatched concepts, and strategy latency.

Not measured here (Phase 2 building-block evals, plan section 6B): verifier precision and
recall, citation validity, similarity score sanity, tokens per job. ``similarity`` (hybrid + rerank)
recall waits for that strategy.
"""

import asyncio
import time
import uuid
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError

from evals.errors import EvalError
from evals.golden import Concept, GoldenCollection, load_collections
from evals.metrics import rate
from evals.retrieval_metrics import Mention, concept_completeness, concepts_in, purity
from evals.retrieval_runs import IndexedCollection, measure_coverage, measure_targeted
from evals.retrieval_specs import RETRIEVAL_METRICS
from evals.schema import Measurement
from evals.stack import EvalStack, open_stack
from evals.suite import SuiteContext
from qumind.core.db.rls import RlsContext
from qumind.core.documents.schemas import CollectionUpsert
from qumind.core.errors import QumindError
from qumind.core.ingestion.reads import CollectionReads
from qumind.core.metering.models import UsageEvent
from qumind.core.retrieval.coverage_repo import CoverageRepo
from qumind.core.retrieval.schemas import RetrievalScope
from qumind.core.retrieval.targeted import TargetedRetriever
from qumind.core.tenancy.commands import NamespaceCommands
from qumind.core.topics.listing import MAX_PAGE_SIZE
from qumind.core.topics.service import TopicService

__all__ = [
    "NAMESPACE_KEY",
    "RETRIEVAL_METRICS",
    "RetrievalPlan",
    "measure_retrieval",
    "measure_retrieval_with_stack",
]

NAMESPACE_KEY = "evals"
_MS_PER_SECOND = 1000


@dataclass(frozen=True, slots=True)
class RetrievalPlan:
    coverage_budgets: tuple[int, ...]
    targeted_budgets: tuple[int, ...]


class _Out:
    """Collects measurements for one language."""

    def __init__(self, language: str) -> None:
        self.language = language
        self.items: list[Measurement] = []

    def add(self, metric: str, value: float, **labels: str) -> None:
        self.items.append(
            Measurement(metric=metric, labels={"language": self.language, **labels}, value=value)
        )


async def _index(stack: EvalStack, golden: GoldenCollection, out: _Out) -> uuid.UUID:
    app, commands = stack.client_app_id, stack.runtime.documents
    collection = await commands.put_collection(
        app, NAMESPACE_KEY, golden.language, CollectionUpsert()
    )
    started = time.perf_counter()
    for doc in golden.documents:
        await commands.put_document(app, NAMESPACE_KEY, golden.language, doc.key, doc.upsert)
    await stack.queue.drain(stack.runtime.handlers)
    elapsed_ms = (time.perf_counter() - started) * _MS_PER_SECOND
    status = await CollectionReads(stack.runtime.database).collection_status(
        app, NAMESPACE_KEY, golden.language
    )
    count = len(golden.documents)
    out.add("indexing.failed_document_rate", rate(count - status.indexed_count, count, empty=0.0))
    out.add("indexing.latency_ms_per_document", elapsed_ms / count)
    out.add("indexing.chunk_count", float(status.chunk_count))
    return collection.id


async def _record_tokens(
    stack: EvalStack, scope: RetrievalScope, golden: GoldenCollection, out: _Out
) -> None:
    stmt = (
        select(
            UsageEvent.role,
            func.sum(UsageEvent.input_tokens + UsageEvent.output_tokens),
            func.coalesce(func.sum(UsageEvent.estimated_input_tokens), 0),
        )
        .where(
            UsageEvent.namespace_id == scope.namespace_id,
            UsageEvent.collection_key == golden.language,
        )
        .group_by(UsageEvent.role)
    )
    async with stack.runtime.database.unit_of_work(
        RlsContext(namespace_id=scope.namespace_id)
    ) as s:
        rows = (await s.execute(stmt)).all()
    count = len(golden.documents)
    for role, tokens, estimated in sorted(rows):
        out.add("indexing.model_tokens_per_document", int(tokens) / count, role=role)
        out.add(
            "indexing.estimated_input_tokens_per_document", int(estimated or 0) / count, role=role
        )


async def _topic_labels(stack: EvalStack, language: str) -> dict[uuid.UUID, str]:
    reads = CollectionReads(stack.runtime.database)
    labels: dict[uuid.UUID, str] = {}
    cursor: str | None = None
    while True:
        page = await reads.list_topics(
            stack.client_app_id, NAMESPACE_KEY, language, cursor=cursor, limit=MAX_PAGE_SIZE
        )
        labels.update({topic.id: topic.label for topic in page.items})
        if page.next_cursor is None:
            return labels
        cursor = page.next_cursor


async def _snapshot(
    stack: EvalStack, scope: RetrievalScope, golden: GoldenCollection
) -> IndexedCollection:
    repo = CoverageRepo()
    async with stack.runtime.database.unit_of_work(
        RlsContext(namespace_id=scope.namespace_id)
    ) as s:
        candidates = await repo.list_candidates(s, scope)
        chunks = await repo.load_chunks(s, scope, [c.chunk_id for c in candidates])
        links = await repo.list_topic_links(s, scope)
    return IndexedCollection(
        golden=golden,
        scope=scope,
        candidates=tuple(candidates),
        chunks={chunk.chunk_id: chunk for chunk in chunks},
        links=tuple(links),
        topic_labels=await _topic_labels(stack, golden.language),
        chunk_concepts={
            chunk.chunk_id: concepts_in(chunk.text, golden.concepts) for chunk in chunks
        },
    )


def _mentions(indexed: IndexedCollection) -> list[Mention]:
    """One per (topic, document): the concepts the topic's linked chunks there carry."""
    carried: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
    for link in indexed.links:
        chunk = indexed.chunks[link.chunk_id]
        carried[(str(link.topic_id), chunk.document_key)] |= indexed.chunk_concepts[chunk.chunk_id]
    return [(topic, doc, frozenset(c)) for (topic, doc), c in sorted(carried.items())]


def _documents_by_concept(indexed: IndexedCollection) -> dict[str, frozenset[str]]:
    documents: defaultdict[str, set[str]] = defaultdict(set)
    for chunk in indexed.chunks.values():
        for concept in indexed.chunk_concepts[chunk.chunk_id]:
            documents[concept].add(chunk.document_key)
    return {concept: frozenset(docs) for concept, docs in documents.items()}


def _record_topics(indexed: IndexedCollection, out: _Out) -> None:
    mentions = _mentions(indexed)
    concepts = indexed.golden.concepts
    out.add("topics.purity", purity([(topic, carried) for topic, _, carried in mentions]))
    out.add("topics.completeness", concept_completeness(mentions, _documents_by_concept(indexed)))
    live = {link.topic_id for link in indexed.links}
    out.add("topics.topics_per_concept", len(live) / len(concepts))
    phrases = [phrase for concept in concepts for phrase in concept.evidence]
    reachable = len(indexed.reachable_evidence(phrases))
    out.add("retrieval.evidence_reachability", reachable / len(phrases))


async def _measure_language(
    stack: EvalStack, namespace_id: uuid.UUID, golden: GoldenCollection, plan: RetrievalPlan
) -> list[Measurement]:
    out = _Out(golden.language)
    collection_id = await _index(stack, golden, out)
    scope = RetrievalScope(
        namespace_id=namespace_id,
        collection_ids=(collection_id,),
        embedding_model=stack.embedder.model,
    )
    await _record_tokens(stack, scope, golden, out)
    indexed = await _snapshot(stack, scope, golden)
    _record_topics(indexed, out)
    db = stack.runtime.database
    coverage_ms: list[float] = []
    for budget in plan.coverage_budgets:
        result = await measure_coverage(db, indexed, budget)
        b = str(budget)
        out.add("coverage.evenness", result.evenness, budget=b, strategy="coverage")
        out.add(
            "coverage.evenness",
            result.reference_evenness,
            budget=b,
            strategy="path_order_reference",
        )
        out.add("coverage.series_evenness", result.series_evenness, budget=b)
        out.add("coverage.series_group_recall", result.series_group_recall, budget=b)
        out.add("coverage.budget_utilization", result.budget_utilization, budget=b)
        coverage_ms.append(result.latency_ms)
    retriever = TargetedRetriever(TopicService(stack.settings.topics))
    targeted_ms: list[float] = []
    for budget in plan.targeted_budgets:
        targeted = await measure_targeted(db, indexed, retriever, budget)
        out.add("targeted.recall", targeted.recall, budget=str(budget))
        out.add("targeted.precision", targeted.precision, budget=str(budget))
        out.add("targeted.unmatched_concept_rate", targeted.unmatched_rate, budget=str(budget))
        targeted_ms.append(targeted.latency_ms)
    out.add("retrieval.latency_ms", sum(coverage_ms) / len(coverage_ms), strategy="coverage")
    out.add("retrieval.latency_ms", sum(targeted_ms) / len(targeted_ms), strategy="targeted")
    return out.items


def _all_concepts(collections: Sequence[GoldenCollection]) -> tuple[Concept, ...]:
    return tuple(concept for collection in collections for concept in collection.concepts)


async def measure_retrieval_with_stack(
    stack: EvalStack,
    namespace_id: uuid.UUID,
    collections: Sequence[GoldenCollection],
    plan: RetrievalPlan,
) -> list[Measurement]:
    """Run retrieval evals against an already-open ``EvalStack``."""
    measurements: list[Measurement] = []
    for golden in collections:
        measurements.extend(await _measure_language(stack, namespace_id, golden, plan))
    return measurements


async def measure_retrieval(context: SuiteContext, plan: RetrievalPlan) -> list[Measurement]:
    collections = await asyncio.to_thread(load_collections, context.data_dir)
    try:
        async with open_stack(
            context.models, context.database, _all_concepts(collections)
        ) as stack:
            namespace = await NamespaceCommands(stack.runtime.database, queue=stack.queue).put(
                stack.client_app_id, NAMESPACE_KEY
            )
            return await measure_retrieval_with_stack(stack, namespace.id, collections, plan)
    except QumindError as error:
        raise EvalError(f"the engine rejected an eval step: {error.code}") from error
    except (SQLAlchemyError, OSError) as error:
        raise EvalError(
            f"the eval database or a model server failed: {type(error).__name__}"
        ) from error
