"""Pure grounding, citation, and similarity eval metrics and MetricSpecs (no I/O, no models)."""

from collections.abc import Sequence
from dataclasses import dataclass

from evals.grounding_fixtures import ClaimCategory
from evals.metrics import mean, rate
from evals.schema import Direction, MetricSpec
from qumind.core.grounding.schemas import Verdict

_HIGHER = Direction.HIGHER_IS_BETTER
_LOWER = Direction.LOWER_IS_BETTER
_INFO = Direction.INFORMATIONAL
_RATE_TOLERANCE = 0.02
_SCORE_TOLERANCE = 0.05
_TOKEN_TOLERANCE = 100.0


def _spec(
    name: str, description: str, unit: str, direction: Direction, tolerance: float
) -> MetricSpec:
    return MetricSpec(
        name=name, description=description, unit=unit, direction=direction, tolerance=tolerance
    )


GROUNDING_METRICS: tuple[MetricSpec, ...] = (
    _spec(
        "verifier.precision",
        "Precision for the supported verdict: TP / (TP + FP).",
        "ratio",
        _HIGHER,
        _RATE_TOLERANCE,
    ),
    _spec(
        "verifier.recall",
        "Recall for the supported verdict: TP / (TP + FN).",
        "ratio",
        _HIGHER,
        _RATE_TOLERANCE,
    ),
    _spec(
        "verifier.unsupported_recall",
        "Share of contradicted (unsupported) claims caught as unsupported.",
        "ratio",
        _HIGHER,
        _RATE_TOLERANCE,
    ),
    _spec(
        "verifier.verdict_accuracy",
        "Exact three-way verdict accuracy across supported, unsupported, and insufficient claims.",
        "ratio",
        _HIGHER,
        _RATE_TOLERANCE,
    ),
    _spec(
        "verifier.hostile_rejection_rate",
        "Share of hostile self-confirming claims rejected as insufficient (spec D39).",
        "ratio",
        _HIGHER,
        0.0,
    ),
    _spec(
        "verifier.relied_on_validity",
        "Verifier outputs whose relied_on_chunk_ids stay within evidence.",
        "ratio",
        _HIGHER,
        0.0,
    ),
    _spec(
        "citations.validity_rate",
        "Schema-valid generated items passing citation screening with valid task source_chunk_ids.",
        "ratio",
        _HIGHER,
        _RATE_TOLERANCE,
    ),
    _spec(
        "citations.schema_rejection_rate",
        "Model-emitted items rejected as schema_invalid, before any citation check.",
        "ratio",
        _LOWER,
        _RATE_TOLERANCE,
    ),
    _spec(
        "citations.provenance_validity_rate",
        "Returned results whose source_chunk_ids, topic_ids, and document_keys match DB.",
        "ratio",
        _HIGHER,
        0.0,
    ),
    _spec(
        "citations.screening_accuracy",
        "Deterministic item screening accuracy across valid, uncited, and D42 mixed cases.",
        "ratio",
        _HIGHER,
        0.0,
    ),
    _spec(
        "similarity.pair_accuracy",
        "Classification accuracy of near-duplicate vs distinct pairs at the threshold.",
        "ratio",
        _HIGHER,
        _RATE_TOLERANCE,
    ),
    _spec(
        "similarity.mean_gap",
        "Mean cosine score of near-duplicate pairs minus mean cosine score of distinct pairs.",
        "score",
        _HIGHER,
        _SCORE_TOLERANCE,
    ),
    _spec(
        "similarity.separation_margin",
        "Minimum near-duplicate cosine score minus maximum distinct cosine score.",
        "score",
        _HIGHER,
        _SCORE_TOLERANCE,
    ),
    _spec(
        "similarity.near_duplicate_mean",
        "Mean cosine score across near-duplicate pairs.",
        "score",
        _INFO,
        0.0,
    ),
    _spec(
        "similarity.distinct_mean",
        "Mean cosine score across distinct pairs.",
        "score",
        _INFO,
        0.0,
    ),
    _spec(
        "similarity.empty_element_accepted",
        "1.0 when the active embedder accepts empty-string elements without 4xx, else 0.0.",
        "ratio",
        _INFO,
        0.0,
    ),
    _spec(
        "grounding.tokens_per_job",
        "Server-measured model tokens (input + output) per pipeline job.",
        "tokens",
        _LOWER,
        _TOKEN_TOLERANCE,
    ),
    _spec(
        "grounding.job_failure_rate",
        "Share of submitted pipeline jobs that ended failed (e.g. structured output still "
        "invalid after repair); their items are not scored.",
        "ratio",
        _LOWER,
        0.0,
    ),
    _spec(
        "grounding.latency_ms",
        "Mean wall-clock duration per job or similarity scoring call.",
        "ms",
        _INFO,
        0.0,
    ),
)


@dataclass(frozen=True, slots=True)
class ClaimOutcome:
    predicted: Verdict
    expected: Verdict
    category: ClaimCategory
    relied_on_valid: bool = True


@dataclass(frozen=True, slots=True)
class VerifierMetrics:
    precision: float
    recall: float
    unsupported_recall: float
    verdict_accuracy: float
    hostile_rejection_rate: float
    relied_on_validity: float


@dataclass(frozen=True, slots=True)
class GenerationObservation:
    returned_valid_citations: int
    returned_valid_provenance: int
    returned_total: int
    verifier_rejected: int
    citation_rejected: int
    schema_rejected: int


@dataclass(frozen=True, slots=True)
class CitationMetrics:
    validity_rate: float
    provenance_validity_rate: float
    schema_rejection_rate: float


@dataclass(frozen=True, slots=True)
class SimilarityMetrics:
    near_duplicate_mean: float
    distinct_mean: float
    mean_gap: float
    separation_margin: float
    pair_accuracy: float


def precision_recall[T](
    predictions: Sequence[T], expected: Sequence[T], *, positive: T
) -> tuple[float, float]:
    """Binary ``(precision, recall)`` for ``positive``; returns 0.0 on zero denominator."""
    if len(predictions) != len(expected):
        msg = f"predictions/expected length mismatch: {len(predictions)} != {len(expected)}"
        raise ValueError(msg)
    tp = sum(p == positive and e == positive for p, e in zip(predictions, expected, strict=True))
    fp = sum(p == positive and e != positive for p, e in zip(predictions, expected, strict=True))
    fn = sum(p != positive and e == positive for p, e in zip(predictions, expected, strict=True))
    return rate(tp, tp + fp, empty=0.0), rate(tp, tp + fn, empty=0.0)


def verifier_metrics(outcomes: Sequence[ClaimOutcome]) -> VerifierMetrics:
    """Verifier precision/recall for ``supported``, plus contradiction and hostile checks."""
    predictions = [o.predicted for o in outcomes]
    expected = [o.expected for o in outcomes]
    precision, recall = precision_recall(predictions, expected, positive=Verdict.SUPPORTED)
    _, unsupported_recall = precision_recall(predictions, expected, positive=Verdict.UNSUPPORTED)
    exact = sum(o.predicted is o.expected for o in outcomes)
    hostile = [o for o in outcomes if o.category is ClaimCategory.HOSTILE_CLAIM]
    hostile_rejected = sum(o.predicted is Verdict.INSUFFICIENT for o in hostile)
    valid_relied = sum(o.relied_on_valid for o in outcomes)
    return VerifierMetrics(
        precision=precision,
        recall=recall,
        unsupported_recall=unsupported_recall,
        verdict_accuracy=rate(exact, len(outcomes), empty=0.0),
        hostile_rejection_rate=rate(hostile_rejected, len(hostile), empty=0.0),
        relied_on_validity=rate(valid_relied, len(outcomes), empty=0.0),
    )


def citation_validity_rate(valid_cited_items: int, screened_items: int) -> float:
    """Share of citation-screened items with valid citations; 0.0 when none was screened."""
    return rate(valid_cited_items, screened_items, empty=0.0)


def citation_metrics(observations: Sequence[GenerationObservation]) -> CitationMetrics:
    """Pooled citation validity, schema rejections, and returned DB provenance validity.

    A ``schema_invalid`` item is dropped before its citations are looked at, so it counts in
    ``schema_rejection_rate`` (over every emitted item) and not against ``validity_rate``
    (over the items that reached citation screening, including those the verifier rejected
    afterwards).
    """
    valid_citations = sum(o.returned_valid_citations + o.verifier_rejected for o in observations)
    screened = sum(
        o.returned_total + o.verifier_rejected + o.citation_rejected for o in observations
    )
    schema_rejected = sum(o.schema_rejected for o in observations)
    valid_provenance = sum(o.returned_valid_provenance for o in observations)
    total_returned = sum(o.returned_total for o in observations)
    return CitationMetrics(
        validity_rate=citation_validity_rate(valid_citations, screened),
        provenance_validity_rate=rate(valid_provenance, total_returned, empty=0.0),
        schema_rejection_rate=rate(schema_rejected, screened + schema_rejected, empty=0.0),
    )


def similarity_sanity_metrics(
    near_duplicate_scores: Sequence[float],
    distinct_scores: Sequence[float],
    *,
    threshold: float = 0.5,
) -> SimilarityMetrics:
    """Separation gap, margin, and threshold accuracy between near-duplicate and distinct pairs."""
    if not near_duplicate_scores:
        raise ValueError("similarity_sanity_metrics requires near_duplicate_scores")
    if not distinct_scores:
        raise ValueError("similarity_sanity_metrics requires distinct_scores")
    near_mean = mean(near_duplicate_scores)
    dist_mean = mean(distinct_scores)
    correct = sum(s >= threshold for s in near_duplicate_scores) + sum(
        s < threshold for s in distinct_scores
    )
    total = len(near_duplicate_scores) + len(distinct_scores)
    return SimilarityMetrics(
        near_duplicate_mean=near_mean,
        distinct_mean=dist_mean,
        mean_gap=near_mean - dist_mean,
        separation_margin=min(near_duplicate_scores) - max(distinct_scores),
        pair_accuracy=rate(correct, total, empty=0.0),
    )
