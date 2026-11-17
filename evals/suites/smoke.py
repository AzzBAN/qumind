"""Smoke suite: fast and, with ``--models fake``, deterministic. Runs in CI (P1-48).

Two parts, per language:

* **Chunking** (no models, no database): the engine's structure-aware chunker (P1-24, default
  ``ChunkingSettings``) next to the structure-blind reference floor. Token counts use the eval
  instrument (``evals.tokens``), not the chunker's own counter.
* **Retrieval** (``evals.retrieval``, plan P1-47): index the golden collections through the
  worker's handlers into a throwaway database, then measure topics, coverage, and targeted
  retrieval at one budget each. Needs Docker for the database.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from evals.chunking import CHUNKING_METRICS, SPEC_TOKEN_BOUNDS, Chunker, measure_chunking
from evals.corpus import REQUIRED_LANGUAGES, load_documents
from evals.reference_chunkers import fixed_word_windows
from evals.retrieval import RETRIEVAL_METRICS, RetrievalPlan, measure_retrieval
from evals.schema import Measurement
from evals.suite import Suite, SuiteContext
from evals.tokens import heuristic_token_count
from qumind.core.config import DEFAULT_MAX_CHUNKS_PER_DOCUMENT, ChunkingSettings
from qumind.core.ingestion.chunker import StructureAwareChunker
from qumind.core.ingestion.parsers import ParsedDocument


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


async def run_smoke(context: SuiteContext) -> Sequence[Measurement]:
    chunking = await run_chunking(context)
    return [*chunking, *await measure_retrieval(context, SMOKE_PLAN)]


SMOKE = Suite(
    name="smoke",
    description="Chunking, topic merge, and retrieval quality per language on synthetic data.",
    metrics=CHUNKING_METRICS + RETRIEVAL_METRICS,
    run=run_smoke,
)
