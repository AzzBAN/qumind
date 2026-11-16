"""The core heuristic token counter: deterministic, model-agnostic, and errs high."""

import pytest

from qumind.core.ingestion.tokens import DEFAULT_TOKEN_COUNTER, HeuristicTokenCounter


def test_empty_text_counts_zero_tokens() -> None:
    assert HeuristicTokenCounter().count("") == 0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("abcd", 2),  # 1 by bytes, 1 word * 4/3 -> 2
        ("abcdefgh", 2),  # 2 by bytes, 2 by words
        ("a b c d e f", 8),  # words dominate: 6 * 4/3 = 8
        ("pengolahan", 3),  # long Indonesian word: bytes dominate (10 / 4 -> 3)
    ],
)
def test_counter_takes_the_larger_of_the_byte_and_word_estimates(text: str, expected: int) -> None:
    assert HeuristicTokenCounter().count(text) == expected


def test_multibyte_scripts_count_more_tokens_than_ascii_of_the_same_length() -> None:
    counter = HeuristicTokenCounter()

    assert counter.count("火山" * 8) > counter.count("ab" * 8)


def test_counter_is_deterministic_and_never_below_the_eval_instrument() -> None:
    text = "Gunung api terbentuk di batas lempeng; magma naik ke permukaan — titik-titik lava."

    first, second = DEFAULT_TOKEN_COUNTER.count(text), DEFAULT_TOKEN_COUNTER.count(text)

    assert first == second
    # The eval heuristic counts characters where the core counter counts bytes.
    assert first >= -(-len(text) // 4)
