"""Generic, deterministic statistics shared by eval metrics (no I/O, no model calls)."""

import math
import re
import unicodedata
from collections.abc import Sequence

_WORD = re.compile(r"\w+")
METRIC_DECIMALS = 4


def normalized_words(text: str) -> tuple[str, ...]:
    """NFC, casefolded ``\\w+`` runs: punctuation, markdown syntax, and spacing are ignored."""
    return tuple(word.casefold() for word in _WORD.findall(unicodedata.normalize("NFC", text)))


def shingles(words: Sequence[str], size: int) -> frozenset[tuple[str, ...]]:
    """Contiguous ``size``-word windows; a shorter, non-empty sequence is one shingle."""
    if not words:
        return frozenset()
    if len(words) < size:
        return frozenset({tuple(words)})
    return frozenset(tuple(words[i : i + size]) for i in range(len(words) - size + 1))


def jaccard[T](left: frozenset[T], right: frozenset[T]) -> float:
    """Set overlap in ``[0, 1]``; two empty sets are identical (1.0)."""
    union = left | right
    if not union:
        return 1.0
    return len(left & right) / len(union)


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (``q`` in 0..100): always one of ``values``, never interpolated."""
    if not values:
        raise ValueError("percentile of empty values")
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def rate(numerator: int, denominator: int, *, empty: float) -> float:
    """``numerator / denominator``, or ``empty`` when there is nothing to measure."""
    if denominator == 0:
        return empty
    return numerator / denominator


def mean(values: Sequence[float], *, empty: float = 0.0) -> float:
    """Arithmetic mean of ``values``, or ``empty`` when empty."""
    if not values:
        return empty
    return math.fsum(values) / len(values)


def normalized_entropy(weights: Sequence[float]) -> float:
    """Shannon entropy of the weights' shares over ``ln(len(weights))``, in ``[0, 1]``.

    1.0 is a perfectly even spread; 0.0 is everything in one slot (or nothing at all). Zero
    weights count as empty slots, so a slot that got nothing lowers the score. One slot is
    trivially even (1.0).
    """
    if any(weight < 0 for weight in weights):
        raise ValueError("weights must not be negative")
    total = math.fsum(weights)
    if total == 0:
        return 0.0
    if len(weights) == 1:
        return 1.0
    shares = [weight / total for weight in weights if weight > 0]
    entropy = -math.fsum(share * math.log(share) for share in shares)
    return max(0.0, entropy / math.log(len(weights)))  # one non-zero share gives -0.0


def contains_phrase(words: Sequence[str], phrase: Sequence[str]) -> bool:
    """Whether ``phrase`` occurs in ``words`` as a contiguous run (both ``normalized_words``)."""
    if not phrase:
        raise ValueError("phrase must not be empty")
    size = len(phrase)
    target = tuple(phrase)
    return any(tuple(words[i : i + size]) == target for i in range(len(words) - size + 1))


def round_metric(value: float) -> float:
    """Round for the report, so baselines are stable across platforms."""
    return round(value, METRIC_DECIMALS)
