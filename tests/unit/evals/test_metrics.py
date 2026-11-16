"""Generic eval statistics: word normalization, shingles, Jaccard, percentiles, rates."""

import pytest

from evals.metrics import jaccard, normalized_words, percentile, rate, shingles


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
