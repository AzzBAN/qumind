"""Smoke suite: fast and, with ``--models fake``, deterministic. Runs in CI (P1-48, P2B-13).

Parts, per language (``en``, ``id``):

* **Chunking** (no models, no database): the engine's structure-aware chunker (P1-24, default
  ``ChunkingSettings``) next to the structure-blind reference floor. Token counts use the eval
  instrument (``evals.tokens``), not the chunker's own counter.
* **Retrieval** (``evals.retrieval``, plan P1-47): index the golden collections through the
  worker's handlers into a throwaway database, then measure topics, coverage, and targeted
  retrieval at one budget each.
* **Grounding & similarity** (``evals.grounding``, plan P2B-13): index the grounding collections,
  run ``grounding_check``, deterministic citation screening + live ``grounded_generation``, and
  ``SimilarityService`` pair sanity + empty-element probe.
"""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy.exc import SQLAlchemyError

from evals.chunking import CHUNKING_METRICS, SPEC_TOKEN_BOUNDS, Chunker, measure_chunking
from evals.corpus import REQUIRED_LANGUAGES, load_documents
from evals.errors import EvalError
from evals.golden import load_collections
from evals.grounding import (
    GROUNDING_METRICS,
    GroundingPlan,
    measure_grounding_with_stack,
)
from evals.grounding_fixtures import load_all_grounding_fixtures
from evals.reference_chunkers import fixed_word_windows
from evals.retrieval import (
    NAMESPACE_KEY,
    RETRIEVAL_METRICS,
    RetrievalPlan,
    measure_retrieval_with_stack,
)
from evals.schema import Measurement
from evals.stack import open_stack
from evals.suite import Suite, SuiteContext
from evals.tokens import heuristic_token_count
from qumind.core.config import DEFAULT_MAX_CHUNKS_PER_DOCUMENT, ChunkingSettings
from qumind.core.errors import QumindError
from qumind.core.ingestion.chunker import StructureAwareChunker
from qumind.core.ingestion.parsers import ParsedDocument
from qumind.core.tenancy.commands import NamespaceCommands


@dataclass(frozen=True, slots=True)
class NamedChunker:
    name: str
    chunker: Chunker


def structure_aware_chunker(settings: ChunkingSettings | None = None) -> Chunker:
    """The engine's chunker with the default (or given) settings, as chunk texts."""
    chunker = StructureAwareChunker(
        settings or ChunkingSettings(), max_chunks=DEFAULT_MAX_CHUNKS_PER_DOCUMENT
    )

    def chunk(document: ParsedDocument, /) -> list[str]:
        return [chunk.text for chunk in chunker.chunk(document)]

    return chunk


CHUNKERS: tuple[NamedChunker, ...] = (
    NamedChunker("structure_aware", structure_aware_chunker()),
    NamedChunker("fixed_window_reference", fixed_word_windows()),
)


SMOKE_PLAN = RetrievalPlan(coverage_budgets=(2000,), targeted_budgets=(1500,))
GROUNDING_SMOKE_PLAN = GroundingPlan(similarity_thresholds=(0.5,))


async def run_chunking(context: SuiteContext) -> Sequence[Measurement]:
    documents = await load_documents(context.data_dir)
    measurements: list[Measurement] = []
    for named in CHUNKERS:
        for language in REQUIRED_LANGUAGES:
            parsed = [doc.parsed for doc in documents if doc.language == language]
            result = measure_chunking(
                parsed,
                named.chunker,
                count_tokens=heuristic_token_count,
                bounds=SPEC_TOKEN_BOUNDS,
            )
            measurements.extend(
                Measurement(
                    metric=name, labels={"chunker": named.name, "language": language}, value=value
                )
                for name, value in result.values()
            )
    return measurements


async def run_engine_evals(
    context: SuiteContext,
    retrieval_plan: RetrievalPlan,
    grounding_plan: GroundingPlan,
) -> list[Measurement]:
    """Run retrieval, grounding, citation, and similarity evals in one shared ``open_stack``."""
    collections = await asyncio.to_thread(load_collections, context.data_dir)
    bundles = await asyncio.to_thread(load_all_grounding_fixtures, context.data_dir)
    all_concepts = (
        *(c for col in collections for c in col.concepts),
        *(c for bundle in bundles for c in bundle.collection.concepts),
    )
    try:
        async with open_stack(context.models, context.database, all_concepts) as stack:
            namespace = await NamespaceCommands(stack.runtime.database, queue=stack.queue).put(
                stack.client_app_id, NAMESPACE_KEY
            )
            retrieval = await measure_retrieval_with_stack(
                stack, namespace.id, collections, retrieval_plan
            )
            grounding = await measure_grounding_with_stack(
                stack, namespace.id, bundles, grounding_plan
            )
            return [*retrieval, *grounding]
    except QumindError as error:
        raise EvalError(f"the engine rejected an eval step: {error.code}") from error
    except (SQLAlchemyError, OSError) as error:
        raise EvalError(
            f"the eval database or a model server failed: {type(error).__name__}"
        ) from error


async def run_smoke(context: SuiteContext) -> Sequence[Measurement]:
    chunking = await run_chunking(context)
    engine = await run_engine_evals(context, SMOKE_PLAN, GROUNDING_SMOKE_PLAN)
    return [*chunking, *engine]


SMOKE = Suite(
    name="smoke",
    description=(
        "Chunking, topic merge, retrieval, grounding, citations, and similarity per language."
    ),
    metrics=CHUNKING_METRICS + RETRIEVAL_METRICS + GROUNDING_METRICS,
    run=run_smoke,
)
