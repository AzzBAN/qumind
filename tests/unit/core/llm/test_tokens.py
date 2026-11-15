"""Default token estimator: conservative, model-agnostic, never negative."""

import pytest

from qumind.core.llm.tokens import ESTIMATE_BYTES_PER_TOKEN, estimate_tokens

# Typical subword tokenizers average about four characters per token on Latin-script text.
TYPICAL_CHARS_PER_TOKEN = 4
SAMPLES = {
    "indonesian": "Fotosintesis adalah proses tumbuhan mengubah cahaya matahari menjadi energi.",
    "english": "Photosynthesis is how plants turn sunlight into chemical energy.",
}


@pytest.mark.parametrize(
    ("text", "expected"),
    [("", 0), ("abc", 1), ("abcd", 2), ("abcdef", 2), ("abcdefg", 3)],
)
def test_estimate_rounds_utf8_bytes_up_to_whole_tokens(text: str, expected: int) -> None:
    assert ESTIMATE_BYTES_PER_TOKEN == 3

    assert estimate_tokens(text) == expected


def test_estimate_counts_utf8_bytes_so_non_latin_text_scales_up() -> None:
    latin = "aaaaaa"
    accented = "éééééé"  # same length, two UTF-8 bytes per character

    assert estimate_tokens(accented) == 2 * estimate_tokens(latin)


@pytest.mark.parametrize("text", SAMPLES.values(), ids=SAMPLES.keys())
def test_estimate_is_not_below_a_typical_tokenizer_count(text: str) -> None:
    typical = len(text) / TYPICAL_CHARS_PER_TOKEN

    assert estimate_tokens(text) >= typical
