"""Token counting for evals: the measuring instrument, independent of any chunker.

Models aren't chosen (plan B6), so the default is a conservative heuristic that overestimates
rather than underestimates. When ``qumind.core.ingestion.tokens`` lands (P1-24), a suite may
pass its counter instead; switching counters changes token numbers, so re-save the baseline
in the same change and say so in the PR.
"""

import math
import re
from collections.abc import Callable

type TokenCounter = Callable[[str], int]

_WORD = re.compile(r"\w+")
_CHARS_PER_TOKEN = 4
_TOKENS_PER_WORD = 4 / 3


def heuristic_token_count(text: str) -> int:
    """``max(chars / 4, words * 4/3)``, rounded up; Indonesian affixes push the word term up."""
    by_chars = math.ceil(len(text) / _CHARS_PER_TOKEN)
    by_words = math.ceil(len(_WORD.findall(text)) * _TOKENS_PER_WORD)
    return max(by_chars, by_words)
