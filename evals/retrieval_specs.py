"""Declared retrieval-side metrics (plan P1-47): meaning, unit, direction, and tolerance.

Tolerances are absolute changes allowed in the bad direction against the saved baseline.
Latencies are informational (machine-dependent). Token counts are gated: in fake mode they
are deterministic, so growth means a prompt or chunking change made indexing costlier.
"""

from evals.schema import Direction, MetricSpec

_HIGHER = Direction.HIGHER_IS_BETTER
_LOWER = Direction.LOWER_IS_BETTER
_INFO = Direction.INFORMATIONAL
_SCORE_TOLERANCE = 0.02
_TOKEN_TOLERANCE = 50.0


def _spec(
    name: str, description: str, unit: str, direction: Direction, tolerance: float
) -> MetricSpec:
    return MetricSpec(
        name=name, description=description, unit=unit, direction=direction, tolerance=tolerance
    )


RETRIEVAL_METRICS: tuple[MetricSpec, ...] = (
    _spec("indexing.failed_document_rate", "Golden documents not indexed.", "ratio", _LOWER, 0.0),
    _spec("indexing.latency_ms_per_document", "Indexing wall time per document.", "ms", _INFO, 0.0),
    _spec("indexing.chunk_count", "Served chunks in the collection.", "chunks", _INFO, 0.0),
    _spec(
        "indexing.model_tokens_per_document",
        "Server-measured model tokens (input + output) per indexed document, per role.",
        "tokens",
        _LOWER,
        _TOKEN_TOLERANCE,
    ),
    _spec(
        "indexing.estimated_input_tokens_per_document",
        "Gateway-estimated input tokens per indexed document, per role, for attempts the "
        "server did not measure (failed attempts, or a missing or all-zero usage).",
        "tokens",
        _INFO,
        0.0,
    ),
    _spec(
        "topics.purity",
        "Topic-document mentions that carry the topic's majority concept (no wrong merges).",
        "ratio",
        _HIGHER,
        _SCORE_TOLERANCE,
    ),
    _spec(
        "topics.completeness",
        "Documents carrying a concept that its best topic reaches (no missed merges).",
        "ratio",
        _HIGHER,
        _SCORE_TOLERANCE,
    ),
    _spec(
        "topics.topics_per_concept", "Live canonical topics per gold concept.", "ratio", _INFO, 0.0
    ),
    _spec(
        "retrieval.evidence_reachability",
        "Gold evidence phrases intact in some served chunk.",
        "ratio",
        _HIGHER,
        0.0,
    ),
    _spec(
        "coverage.evenness",
        "Normalized entropy of returned tokens across top-level groups, one call.",
        "ratio",
        _HIGHER,
        _SCORE_TOLERANCE,
    ),
    _spec(
        "coverage.series_evenness",
        "Normalized entropy across groups over a recent_topic_ids series of calls.",
        "ratio",
        _HIGHER,
        _SCORE_TOLERANCE,
    ),
    _spec(
        "coverage.series_group_recall",
        "Top-level groups represented at least once over the series.",
        "ratio",
        _HIGHER,
        0.0,
    ),
    _spec(
        "coverage.budget_utilization", "Returned tokens / budget, one call.", "ratio", _INFO, 0.0
    ),
    _spec(
        "targeted.recall",
        "Mean share of a concept's evidence phrases in what targeted returns for its topic.",
        "ratio",
        _HIGHER,
        _SCORE_TOLERANCE,
    ),
    _spec(
        "targeted.precision",
        "Mean share of returned chunks that carry the requested concept.",
        "ratio",
        _HIGHER,
        _SCORE_TOLERANCE,
    ),
    _spec(
        "targeted.unmatched_concept_rate",
        "Concepts no topic's chunks overlap (nothing a client could request).",
        "ratio",
        _LOWER,
        0.0,
    ),
    _spec("retrieval.latency_ms", "Mean wall time of one strategy call.", "ms", _INFO, 0.0),
)
