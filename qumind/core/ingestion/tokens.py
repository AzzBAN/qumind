"""Token counting for chunk sizing and budgets (plan B6).

Models aren't chosen, so nothing in core may depend on one model's tokenizer. ``TokenCounter``
is the seam: the default ``HeuristicTokenCounter`` is a deterministic, model-agnostic estimate,
and an adapter over a **local** tokenizer file can implement the same Protocol later (never a
hosted tokenizer, never a hub download). Measured usage tokens always come from the model
server; this counter is only for sizing.

The heuristic is ``max(ceil(utf8_bytes / 4), ceil(words * 4/3))``:

- Subword tokenizers average about 4 characters per token on English prose and somewhat fewer
  on Indonesian, whose affixed words (``pengolahan``, ``dikeringkan``) are long; the byte term
  dominates there. Counting UTF-8 bytes rather than characters raises the estimate for
  non-Latin scripts, whose characters take 2 to 4 bytes and usually cost more tokens each.
- Short words cost at least one token each, plus pieces for punctuation; the word term
  (``\\w+`` runs, about 0.75 words per token) dominates for short-word text.

It errs high for Latin-script prose, so a chunk sized to 800 counted tokens stays within 800
real tokens for typical tokenizers. Known gap: scripts written without spaces (Chinese,
Japanese, Thai) form one long ``\\w+`` run, so only the byte term applies and it can undercount
them; revisit with a local tokenizer adapter if a client needs those languages.
On ASCII text this equals the eval instrument in ``evals/tokens.py``, and it is never lower.
"""

import math
import re
from dataclasses import dataclass
from typing import Final, Protocol

BYTES_PER_TOKEN: Final = 4
TOKENS_PER_WORD: Final = 4 / 3
_WORD = re.compile(r"\w+")


class TokenCounter(Protocol):
    def count(self, text: str) -> int:
        """Tokens ``text`` costs. Deterministic; ``0`` only for empty text."""
        ...


@dataclass(frozen=True, slots=True)
class HeuristicTokenCounter:
    """The default counter: ``max(ceil(bytes / 4), ceil(words * 4/3))`` (see module doc)."""

    def count(self, text: str) -> int:
        by_bytes = math.ceil(len(text.encode("utf-8")) / BYTES_PER_TOKEN)
        by_words = math.ceil(len(_WORD.findall(text)) * TOKENS_PER_WORD)
        return max(by_bytes, by_words)


DEFAULT_TOKEN_COUNTER: Final = HeuristicTokenCounter()
