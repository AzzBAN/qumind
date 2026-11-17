"""Generic eval statistics: words, shingles, Jaccard, percentiles, rates, evenness, phrases."""

import pytest

from evals.metrics import (
    contains_phrase,
    jaccard,
    normalized_entropy,
    normalized_words,
    percentile,
    rate,
    shingles,
)


def test_normalized_words_casefolds_and_drops_punctuation() -> None:
    assert normalized_words("Penguapan, KONDENSASI; dan presipitasi.") == (
        "penguapan",
        "kondensasi",
        "dan",
        "presipitasi",
    )


def test_normalized_words_keeps_indonesian_reduplication_as_two_words() -> None:
    assert normalized_words("anak-anak") == ("anak", "anak")


def test_shingles_of_long_sequence_are_contiguous_windows() -> None:
    assert shingles(("a", "b", "c", "d"), 3) == frozenset({("a", "b", "c"), ("b", "c", "d")})


def test_shingles_of_short_sequence_is_the_whole_sequence() -> None:
    assert shingles(("a", "b"), 3) == frozenset({("a", "b")})


def test_shingles_of_empty_sequence_is_empty() -> None:
    assert shingles((), 3) == frozenset()


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        (frozenset({1, 2}), frozenset({1, 2}), 1.0),
        (frozenset({1, 2}), frozenset({3, 4}), 0.0),
        (frozenset({1, 2, 3}), frozenset({2, 3, 4}), 0.5),
        (frozenset(), frozenset(), 1.0),
    ],
)
def test_jaccard_known_values(left: frozenset[int], right: frozenset[int], expected: float) -> None:
    assert jaccard(left, right) == expected


@pytest.mark.parametrize(
    ("q", "expected"),
    [(0, 10.0), (10, 10.0), (50, 50.0), (90, 90.0), (100, 100.0)],
)
def test_percentile_nearest_rank_known_values(q: float, expected: float) -> None:
    values = [float(v) for v in range(100, 0, -10)]  # 100, 90, ..., 10 (unsorted input)

    assert percentile(values, q) == expected


def test_percentile_of_empty_values_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        percentile([], 50)


def test_rate_uses_empty_value_when_denominator_is_zero() -> None:
    assert rate(0, 0, empty=1.0) == 1.0
    assert rate(1, 4, empty=1.0) == 0.25


@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        ((1, 1, 1, 1), 1.0),
        ((5, 0, 0, 0), 0.0),
        ((1, 1, 0, 0), 0.5),
        ((2, 1, 1), 0.9464),
        ((300, 300), 1.0),
        ((7,), 1.0),
        ((0, 0, 0), 0.0),
    ],
)
def test_metrics_coverage_evenness_known_values(
    weights: tuple[float, ...], expected: float
) -> None:
    assert normalized_entropy(weights) == pytest.approx(expected, abs=1e-4)


def test_normalized_entropy_rejects_negative_weights() -> None:
    with pytest.raises(ValueError, match="negative"):
        normalized_entropy((1, -1))


@pytest.mark.parametrize(
    ("text", "phrase", "expected"),
    [
        ("Lava flows, slowly; downhill.", "flows slowly", True),
        ("lahar dapat datang", "Lahar dapat", True),
        ("the river valleys as a lahar", "valleys a lahar", False),
        ("short", "much longer phrase", False),
    ],
)
def test_contains_phrase_matches_contiguous_normalized_words(
    text: str, phrase: str, expected: bool
) -> None:
    assert contains_phrase(normalized_words(text), normalized_words(phrase)) is expected


def test_contains_phrase_rejects_an_empty_phrase() -> None:
    with pytest.raises(ValueError, match="empty"):
        contains_phrase(("a",), ())
