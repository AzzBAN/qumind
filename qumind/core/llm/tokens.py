"""Input-token estimates for attempts the server did not measure (plan B6, D12).

Measured tokens always come from the server's ``usage`` field. When an attempt has none (a
failed, cancelled, or malformed attempt, a server that omits ``usage``, or one that reports
zero prompt tokens for non-empty input), the gateway fills
``ModelCallUsage.estimated_input_tokens`` with a ``TokenEstimator`` so metering can still
account for the prompt the server probably processed.

``TokenEstimator`` is a plain ``Callable[[str], int]`` so that the plan-B6 ``TokenCounter``
(heuristic, or an optional adapter over a local tokenizer file) can be passed in later as a
bound method without changing the gateway.
"""

from collections.abc import Callable
from typing import Final

type TokenEstimator = Callable[[str], int]

# Subword tokenizers average about 4 UTF-8 bytes per token on English and roughly 3.5 to 4 on
# Indonesian. Dividing by 3 (and rounding up) over-counts those, so the estimate errs toward
# more tokens, i.e. never under-reports cost or load. Counting bytes rather than characters
# scales the estimate up for non-Latin scripts, whose characters take 2 to 4 bytes and tend to
# cost more tokens each. It is a heuristic, not an upper bound for every tokenizer.
ESTIMATE_BYTES_PER_TOKEN: Final = 3


def estimate_tokens(text: str) -> int:
    """Default conservative estimate: UTF-8 bytes / 3, rounded up. Model-agnostic."""
    return -(-len(text.encode("utf-8")) // ESTIMATE_BYTES_PER_TOKEN)
