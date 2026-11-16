"""Smoke suite: fast, deterministic, no model server. Runs in CI (P1-48) and on demand.

Today it measures chunking only, per chunker and per language: the engine's structure-aware
chunker (P1-24, default ``ChunkingSettings``) next to the structure-blind reference floor.
Token counts use the eval instrument (``evals.tokens``), not the chunker's own counter.
P1-47 adds retrieval metrics (coverage evenness, targeted recall, topic-merge purity) over the
fakes in ``tests.fakes``, gated on ``context.models``.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from evals.chunking import CHUNKING_METRICS, SPEC_TOKEN_BOUNDS, Chunker, measure_chunking
from evals.corpus import REQUIRED_LANGUAGES, load_documents
from evals.reference_chunkers import fixed_word_windows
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


async def run_smoke(context: SuiteContext) -> Sequence[Measurement]:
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


SMOKE = Suite(
    name="smoke",
    description="Chunking quality per chunker and language on the synthetic corpus.",
    metrics=CHUNKING_METRICS,
    run=run_smoke,
)
