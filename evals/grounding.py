"""Grounding, citation, and similarity eval runner (plan P2B-13).

For each required language (``en``, ``id``):
1. Index ``<language>/grounding/collection.json`` into a dedicated eval collection
   (``grounding-<language>``) and resolve each fixture passage to its served ``chunk_id``.
2. Run ``grounding_check`` jobs through ``JobOperations`` + ``InlineQueue`` to measure verifier
   precision/recall, contradiction recall, verdict accuracy, hostile-claim rejection, relied-on
   validity, tokens per job (from ``usage_event``), and latency.
3. Run deterministic D42 screening over ``citation_cases`` and live ``grounded_generation`` jobs
   over ``generation_tasks`` to measure citation validity, schema rejections (reported apart,
   so a ``schema_invalid`` item is not read as a citation failure), DB provenance validity,
   tokens per job, and latency.
4. Score ``similarity_pairs.json`` through ``SimilarityOperations`` (``SimilarityService`` +
   ``Embedder`` + ``RequestUsage`` metering) and probe empty-string ``""`` element behavior.

A pipeline job that runs and ends ``failed`` (for example ``structured_output_invalid`` from a
weak local model) is a quality result, not a harness error: it counts toward
``grounding.job_failure_rate`` (per pipeline, emitted every run) and its items are not scored.
Item metrics, tokens, and latency cover succeeded jobs only and are omitted when none
succeeded. Queue drain failures, succeeded jobs without output, and unexpected job states
still raise ``EvalError``.
"""

import asyncio
import re
import sys
import time
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from sqlalchemy.exc import SQLAlchemyError

from evals.errors import EvalError
from evals.grounding_fixtures import (
    CitationCase,
    CitationOutcome,
    GroundingFixtures,
    Passage,
    SimilarityPairCategory,
    load_all_grounding_fixtures,
)
from evals.grounding_metrics import (
    GROUNDING_METRICS,
    ClaimOutcome,
    GenerationObservation,
    citation_metrics,
    similarity_sanity_metrics,
    verifier_metrics,
)
from evals.metrics import contains_phrase, mean, normalized_words, rate
from evals.retrieval import NAMESPACE_KEY
from evals.schema import Measurement
from evals.stack import EvalStack, open_stack
from evals.suite import SuiteContext
from qumind.core.db.rls import RlsContext
from qumind.core.documents.schemas import CollectionUpsert
from qumind.core.errors import QumindError
from qumind.core.grounding.schemas import Verdict, evidence_labels
from qumind.core.jobs.models import JobStatus
from qumind.core.llm.client_schema import validate_client_schema
from qumind.core.llm.errors import ModelRequestRejected
from qumind.core.retrieval.coverage_repo import CoverageRepo
from qumind.core.retrieval.repo import RetrievalRepo
from qumind.core.retrieval.schemas import RetrievalScope, ServedChunk
from qumind.core.similarity.schemas import SimilarityRequest, SimilarityResult
from qumind.core.tenancy.commands import NamespaceCommands
from qumind.pipelines.grounded_generation.generate import screen_items
from qumind.pipelines.grounded_generation.schemas import GroundedGenerationOutput
from qumind.pipelines.grounding_check.config import DEFAULT_MAX_ITEMS
from qumind.pipelines.grounding_check.schemas import GroundingCheckOutput

__all__ = [
    "GROUNDING_METRICS",
    "GroundingPlan",
    "evaluate_citation_cases",
    "measure_grounding",
    "measure_grounding_with_stack",
]

DEFAULT_SIMILARITY_THRESHOLD = 0.5
_COLLECTION_PREFIX = "grounding"
_SIMILARITY_BATCH_SIZE = 10
_MS_PER_SECOND = 1000
_VERIFIER_REJECTED = frozenset({"unsupported", "insufficient"})
_CITATION_REJECTED = frozenset({"uncited", "citation_outside_context"})
_ERROR_CODE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_UNKNOWN_ERROR_CODE = "unknown"


@dataclass(frozen=True, slots=True)
class GroundingPlan:
    similarity_thresholds: tuple[float, ...] = (DEFAULT_SIMILARITY_THRESHOLD,)


class _Out:
    def __init__(self, language: str) -> None:
        self.language = language
        self.items: list[Measurement] = []

    def add(self, metric: str, value: float, **labels: str) -> None:
        self.items.append(
            Measurement(metric=metric, labels={"language": self.language, **labels}, value=value)
        )


def evaluate_citation_cases(
    cases: Sequence[CitationCase],
    passage_to_chunk: Mapping[str, uuid.UUID],
) -> float:
    """Run deterministic D42 screening across ``citation_cases``; returns match accuracy."""
    matched = 0
    for case in cases:
        checked_schema = validate_client_schema(case.output_schema)
        labels = {
            label: passage_to_chunk[pid]
            for label, pid in zip(
                evidence_labels(len(case.evidence_passage_ids)),
                case.evidence_passage_ids,
                strict=True,
            )
        }
        raw = {"data": case.candidate_data, "cited_source_ids": list(case.cited_source_ids)}
        screened = screen_items([raw], checked_schema, labels)
        if case.expected_outcome is CitationOutcome.ACCEPTED:
            ok = len(screened.candidates) == 1 and not screened.rejections
        else:
            expected_reason = case.expected_rejection_reason
            ok = (
                expected_reason is not None
                and not screened.candidates
                and len(screened.rejections) == 1
                and screened.rejections[0].reason == expected_reason.value
            )
        if ok:
            matched += 1
    return rate(matched, len(cases), empty=0.0)


def _resolve_passages(
    passages: Sequence[Passage],
    served_by_id: Mapping[uuid.UUID, ServedChunk],
) -> dict[str, uuid.UUID]:
    by_doc: defaultdict[str, list[ServedChunk]] = defaultdict(list)
    for served in served_by_id.values():
        by_doc[served.chunk.document_key].append(served)
    resolved: dict[str, uuid.UUID] = {}
    for passage in passages:
        candidates = by_doc.get(passage.document_key, ())
        exact = [s for s in candidates if passage.text in s.chunk.text]
        if not exact:
            phrase = normalized_words(passage.text)
            exact = [
                s for s in candidates if contains_phrase(normalized_words(s.chunk.text), phrase)
            ]
        if not exact:
            raise EvalError(f"grounding passage {passage.id!r} was not found in served chunks")
        resolved[passage.id] = exact[0].chunk.chunk_id
    return resolved


async def _index_grounding_collection(
    stack: EvalStack,
    namespace_id: uuid.UUID,
    bundle: GroundingFixtures,
) -> tuple[str, dict[uuid.UUID, ServedChunk], dict[str, uuid.UUID]]:
    app, commands = stack.client_app_id, stack.runtime.documents
    collection_key = f"{_COLLECTION_PREFIX}-{bundle.language}"
    collection = await commands.put_collection(
        app, NAMESPACE_KEY, collection_key, CollectionUpsert()
    )
    for doc in bundle.collection.documents:
        await commands.put_document(app, NAMESPACE_KEY, collection_key, doc.key, doc.upsert)
    drain = await stack.queue.drain(stack.runtime.handlers)
    if drain.failed:
        raise EvalError(f"grounding indexing failed for {bundle.language}: {drain.failed}")
    scope = RetrievalScope(
        namespace_id=namespace_id,
        collection_ids=(collection.id,),
        embedding_model=stack.embedder.model,
    )
    async with stack.runtime.database.unit_of_work(
        RlsContext(namespace_id=namespace_id)
    ) as session:
        candidates = await CoverageRepo().list_candidates(session, scope)
        found = await RetrievalRepo().chunks_by_ids(
            session, scope, [c.chunk_id for c in candidates]
        )
    served_by_id = {served.chunk.chunk_id: served for served in found.chunks}
    return collection_key, served_by_id, _resolve_passages(bundle.passages, served_by_id)


@dataclass(frozen=True, slots=True)
class _JobSucceeded:
    output: Mapping[str, object]
    tokens: int
    elapsed_ms: float


@dataclass(frozen=True, slots=True)
class _JobFailed:
    error_code: str


def _error_code(error: Mapping[str, object] | None) -> str:
    """The job's snake_case error code only; never its message (it may echo model output)."""
    code = error.get("code") if error else None
    if isinstance(code, str) and _ERROR_CODE.fullmatch(code):
        return code
    return _UNKNOWN_ERROR_CODE


async def _run_job(
    stack: EvalStack,
    *,
    pipeline: str,
    language: str,
    idempotency_key: str,
    job_input: Mapping[str, object],
) -> _JobSucceeded | _JobFailed:
    app = stack.client_app_id
    started = time.perf_counter()
    submitted = await stack.runtime.jobs.submit(
        app,
        NAMESPACE_KEY,
        pipeline=pipeline,
        idempotency_key=idempotency_key,
        job_input=job_input,
    )
    drain = await stack.queue.drain(stack.runtime.handlers)
    elapsed_ms = (time.perf_counter() - started) * _MS_PER_SECOND
    if drain.failed:
        raise EvalError(f"{pipeline} queue drain failed: {drain.failed}")
    detail = await stack.runtime.jobs.get(app, NAMESPACE_KEY, submitted.job.id)
    status = detail.job.status
    if status is JobStatus.FAILED:
        code = _error_code(detail.job.error)
        sys.stderr.write(f"eval: {pipeline} job failed (language={language}, code={code})\n")
        return _JobFailed(error_code=code)
    if status is not JobStatus.SUCCEEDED:
        raise EvalError(f"{pipeline} job ended in an unexpected state: {status}")
    if detail.job.output is None:
        raise EvalError(f"{pipeline} job succeeded without output")
    tokens = detail.usage.input_tokens + detail.usage.output_tokens
    return _JobSucceeded(output=detail.job.output, tokens=tokens, elapsed_ms=elapsed_ms)


async def _measure_verifier(
    stack: EvalStack,
    bundle: GroundingFixtures,
    collection_key: str,
    passage_to_chunk: Mapping[str, uuid.UUID],
    out: _Out,
) -> None:
    outcomes: list[ClaimOutcome] = []
    tokens_per_job: list[float] = []
    latencies: list[float] = []
    failed_jobs = 0
    for start in range(0, len(bundle.claims), DEFAULT_MAX_ITEMS):
        batch = bundle.claims[start : start + DEFAULT_MAX_ITEMS]
        run = await _run_job(
            stack,
            pipeline="grounding_check",
            language=bundle.language,
            idempotency_key=f"eval-gc-{bundle.language}-{start}-{uuid.uuid4()}",
            job_input={
                "collection_keys": [collection_key],
                "items": [
                    {
                        "item_key": claim.id,
                        "claim": claim.claim,
                        "chunk_ids": [
                            str(passage_to_chunk[pid]) for pid in claim.evidence_passage_ids
                        ],
                    }
                    for claim in batch
                ],
            },
        )
        if isinstance(run, _JobFailed):
            failed_jobs += 1
            continue
        tokens_per_job.append(float(run.tokens))
        latencies.append(run.elapsed_ms)
        parsed = GroundingCheckOutput.model_validate(run.output)
        for claim, result in zip(batch, parsed.items, strict=True):
            predicted = Verdict(result.verdict)
            expected_cids = {passage_to_chunk[pid] for pid in claim.evidence_passage_ids}
            relied_valid = set(result.relied_on_chunk_ids) <= expected_cids and (
                predicted is not Verdict.SUPPORTED or bool(result.relied_on_chunk_ids)
            )
            outcomes.append(
                ClaimOutcome(
                    predicted=predicted,
                    expected=claim.expected_verdict,
                    category=claim.category,
                    relied_on_valid=relied_valid,
                )
            )
    submitted_jobs = failed_jobs + len(tokens_per_job)
    out.add(
        "grounding.job_failure_rate",
        rate(failed_jobs, submitted_jobs, empty=0.0),
        pipeline="grounding_check",
    )
    if not outcomes:
        return  # every job failed: no verdicts to score, and 0.0 would read as a measurement
    vm = verifier_metrics(outcomes)
    out.add("verifier.precision", vm.precision)
    out.add("verifier.recall", vm.recall)
    out.add("verifier.unsupported_recall", vm.unsupported_recall)
    out.add("verifier.verdict_accuracy", vm.verdict_accuracy)
    out.add("verifier.hostile_rejection_rate", vm.hostile_rejection_rate)
    out.add("verifier.relied_on_validity", vm.relied_on_validity)
    out.add("grounding.tokens_per_job", mean(tokens_per_job), pipeline="grounding_check")
    out.add("grounding.latency_ms", mean(latencies), operation="grounding_check")


async def _measure_citations(
    stack: EvalStack,
    bundle: GroundingFixtures,
    collection_key: str,
    served_by_id: Mapping[uuid.UUID, ServedChunk],
    passage_to_chunk: Mapping[str, uuid.UUID],
    out: _Out,
) -> None:
    out.add(
        "citations.screening_accuracy",
        evaluate_citation_cases(bundle.citation_cases, passage_to_chunk),
    )
    observations: list[GenerationObservation] = []
    tokens_per_job: list[float] = []
    latencies: list[float] = []
    failed_jobs = 0
    for task_fix in bundle.generation_tasks:
        task_cids = tuple(passage_to_chunk[pid] for pid in task_fix.evidence_passage_ids)
        task_cid_set = set(task_cids)
        run = await _run_job(
            stack,
            pipeline="grounded_generation",
            language=bundle.language,
            idempotency_key=f"eval-gg-{bundle.language}-{task_fix.id}-{uuid.uuid4()}",
            job_input={
                "collection_keys": [collection_key],
                "schema": task_fix.output_schema,
                "tasks": [
                    {
                        "task_key": task_fix.id,
                        "instruction": task_fix.instruction,
                        "chunk_ids": [str(cid) for cid in task_cids],
                        "count": task_fix.count,
                    }
                ],
                "verification": task_fix.verification,
            },
        )
        if isinstance(run, _JobFailed):
            failed_jobs += 1
            continue
        tokens_per_job.append(float(run.tokens))
        latencies.append(run.elapsed_ms)
        parsed = GroundedGenerationOutput.model_validate(run.output)
        (task_result,) = parsed.tasks
        valid_citations = 0
        valid_provenance = 0
        for res in task_result.results:
            cit_ok = bool(res.source_chunk_ids) and set(res.source_chunk_ids) <= task_cid_set
            if cit_ok:
                valid_citations += 1
            expected_docs = tuple(
                dict.fromkeys(
                    served_by_id[cid].chunk.document_key
                    for cid in res.source_chunk_ids
                    if cid in served_by_id
                )
            )
            expected_topics = tuple(
                dict.fromkeys(
                    tid
                    for cid in res.source_chunk_ids
                    if cid in served_by_id
                    for tid in served_by_id[cid].topic_ids
                )
            )
            if cit_ok and res.document_keys == expected_docs and res.topic_ids == expected_topics:
                valid_provenance += 1
        observations.append(
            GenerationObservation(
                returned_valid_citations=valid_citations,
                returned_valid_provenance=valid_provenance,
                returned_total=len(task_result.results),
                verifier_rejected=sum(r.reason in _VERIFIER_REJECTED for r in task_result.rejected),
                citation_rejected=sum(r.reason in _CITATION_REJECTED for r in task_result.rejected),
                schema_rejected=sum(r.reason == "schema_invalid" for r in task_result.rejected),
            )
        )
    submitted_jobs = failed_jobs + len(tokens_per_job)
    out.add(
        "grounding.job_failure_rate",
        rate(failed_jobs, submitted_jobs, empty=0.0),
        pipeline="grounded_generation",
    )
    if not observations:
        return  # every job failed: no generated items to score
    cm = citation_metrics(observations)
    out.add("citations.validity_rate", cm.validity_rate)
    out.add("citations.provenance_validity_rate", cm.provenance_validity_rate)
    out.add("citations.schema_rejection_rate", cm.schema_rejection_rate)
    out.add("grounding.tokens_per_job", mean(tokens_per_job), pipeline="grounded_generation")
    out.add("grounding.latency_ms", mean(latencies), operation="grounded_generation")


class _SimilarityClient(Protocol):
    async def score_pairs(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        request: SimilarityRequest,
        *,
        request_id: uuid.UUID | None = None,
    ) -> SimilarityResult: ...


async def _probe_empty_element(similarity: _SimilarityClient, client_app_id: uuid.UUID) -> float:
    """Check whether the active embedder accepts empty-string elements without 4xx rejection."""
    try:
        await similarity.score_pairs(
            client_app_id,
            NAMESPACE_KEY,
            SimilarityRequest(texts=("", ""), min_score=0.0),
        )
        await similarity.score_pairs(
            client_app_id,
            NAMESPACE_KEY,
            SimilarityRequest(texts=("", "probe"), min_score=0.0),
        )
    except ModelRequestRejected:
        return 0.0
    return 1.0


async def _measure_similarity(
    stack: EvalStack,
    bundle: GroundingFixtures,
    plan: GroundingPlan,
    out: _Out,
) -> None:
    near_scores: list[float] = []
    distinct_scores: list[float] = []
    latencies: list[float] = []
    pairs = bundle.similarity_pairs
    for start in range(0, len(pairs), _SIMILARITY_BATCH_SIZE):
        batch = pairs[start : start + _SIMILARITY_BATCH_SIZE]
        started = time.perf_counter()
        result = await stack.runtime.similarity.score_pairs(
            stack.client_app_id,
            NAMESPACE_KEY,
            SimilarityRequest(
                texts=tuple(p.text_a for p in batch),
                against=tuple(p.text_b for p in batch),
                min_score=0.0,
                max_pairs=max(1, len(batch) * len(batch)),
            ),
        )
        latencies.append((time.perf_counter() - started) * _MS_PER_SECOND)
        by_index = {(pair.a, pair.b): pair.score for pair in result.pairs}
        for idx, pair_fix in enumerate(batch):
            score = by_index.get((idx, idx), 0.0)
            if pair_fix.category is SimilarityPairCategory.NEAR_DUPLICATE:
                near_scores.append(score)
            else:
                distinct_scores.append(score)
    empty_accepted = await _probe_empty_element(stack.runtime.similarity, stack.client_app_id)
    summary = similarity_sanity_metrics(
        near_scores, distinct_scores, threshold=plan.similarity_thresholds[0]
    )
    out.add("similarity.near_duplicate_mean", summary.near_duplicate_mean)
    out.add("similarity.distinct_mean", summary.distinct_mean)
    out.add("similarity.mean_gap", summary.mean_gap)
    out.add("similarity.separation_margin", summary.separation_margin)
    out.add("similarity.empty_element_accepted", empty_accepted)
    out.add("grounding.latency_ms", mean(latencies), operation="similarity")
    for threshold in plan.similarity_thresholds:
        at_threshold = similarity_sanity_metrics(near_scores, distinct_scores, threshold=threshold)
        out.add("similarity.pair_accuracy", at_threshold.pair_accuracy, threshold=str(threshold))


async def _measure_language(
    stack: EvalStack,
    namespace_id: uuid.UUID,
    bundle: GroundingFixtures,
    plan: GroundingPlan,
) -> list[Measurement]:
    out = _Out(bundle.language)
    collection_key, served_by_id, passage_to_chunk = await _index_grounding_collection(
        stack, namespace_id, bundle
    )
    await _measure_verifier(stack, bundle, collection_key, passage_to_chunk, out)
    await _measure_citations(stack, bundle, collection_key, served_by_id, passage_to_chunk, out)
    await _measure_similarity(stack, bundle, plan, out)
    return out.items


async def measure_grounding_with_stack(
    stack: EvalStack,
    namespace_id: uuid.UUID,
    bundles: Sequence[GroundingFixtures],
    plan: GroundingPlan,
) -> list[Measurement]:
    """Run grounding, citation, and similarity evals on an already-open ``EvalStack``."""
    measurements: list[Measurement] = []
    for bundle in bundles:
        measurements.extend(await _measure_language(stack, namespace_id, bundle, plan))
    return measurements


async def measure_grounding(context: SuiteContext, plan: GroundingPlan) -> list[Measurement]:
    """Standalone entrypoint opening a throwaway stack for grounding/similarity evals."""
    bundles = await asyncio.to_thread(load_all_grounding_fixtures, context.data_dir)
    concepts = tuple(c for bundle in bundles for c in bundle.collection.concepts)
    try:
        async with open_stack(context.models, context.database, concepts) as stack:
            namespace = await NamespaceCommands(stack.runtime.database, queue=stack.queue).put(
                stack.client_app_id, NAMESPACE_KEY
            )
            return await measure_grounding_with_stack(stack, namespace.id, bundles, plan)
    except QumindError as error:
        raise EvalError(f"the engine rejected an eval step: {error.code}") from error
    except (SQLAlchemyError, OSError) as error:
        raise EvalError(
            f"the eval database or a model server failed: {type(error).__name__}"
        ) from error
