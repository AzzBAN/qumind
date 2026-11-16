"""Smoke suite: fast, deterministic, no model server. Runs in CI (P1-48) and on demand.

Today it measures chunking only, per chunker and per language. P1-24 adds the real chunker
to ``CHUNKERS`` (next to the reference floor) and re-saves ``evals/baselines/smoke.json``.
P1-47 adds retrieval metrics (coverage evenness, targeted recall, topic-merge purity) over
the fakes in ``tests.fakes``, gated on ``context.models``.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from evals.chunking import CHUNKING_METRICS, SPEC_TOKEN_BOUNDS, Chunker, measure_chunking
from evals.corpus import REQUIRED_LANGUAGES, load_documents
from evals.reference_chunkers import fixed_word_windows
from evals.schema import Measurement
from evals.suite import Suite, SuiteContext
from evals.tokens import heuristic_token_count


@dataclass(frozen=True, slots=True)
class NamedChunker:
    name: str
    chunker: Chunker


CHUNKERS: tuple[NamedChunker, ...] = (NamedChunker("fixed_window_reference", fixed_word_windows()),)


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
