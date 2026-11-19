"""Deterministic responder for the ``verifier`` role (plan P2B-04).

``VerifierResponder`` reads a grounding prompt: evidence ``<source id="S1">`` blocks and one
``<source id="claim">`` block. It judges by word overlap, in any language that separates words
with spaces (English and Indonesian fixtures alike):

- an evidence block "matches" when at least ``match_ratio`` of the claim's words appear in it;
- no match: ``insufficient`` with nothing relied on;
- a match whose negation differs from the claim's (``not``/``tidak``/``bukan`` ...):
  ``unsupported``;
- otherwise ``supported``. Every matching block is relied on.

Replies use the verifier's reply fields (``verdict``, ``reason``, ``relied_on_source_ids``),
whatever schema the request carries. Script one-off replies with ``FakeModelServer.script``.
"""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from tests.fakes.responders import ChatRequest, SourceBlock

CLAIM_SOURCE_ID: Final = "claim"
DEFAULT_MATCH_RATIO: Final = 0.6
NEGATIONS: Final = frozenset({"not", "no", "never", "tidak", "bukan", "tak", "belum"})
_WORD = re.compile(r"\w+")


def _words(text: str) -> set[str]:
    return {word.casefold() for word in _WORD.findall(text)}


def _is_negated(words: set[str]) -> bool:
    return bool(words & NEGATIONS)


@dataclass(frozen=True, slots=True)
class VerifierResponder:
    match_ratio: float = DEFAULT_MATCH_RATIO

    def __call__(self, request: ChatRequest) -> str:
        claim = next((s for s in request.sources if s.id == CLAIM_SOURCE_ID), None)
        evidence = [s for s in request.sources if s.id != CLAIM_SOURCE_ID]
        if claim is None:
            return _reply("insufficient", "No claim was given.", [])
        claim_words = _words(claim.text) - NEGATIONS
        matches = self._matches(claim_words, evidence)
        if not matches:
            return _reply("insufficient", "The passages do not address the claim.", [])
        relied = [source.id for source in matches]
        if any(_is_negated(_words(s.text)) != _is_negated(_words(claim.text)) for s in matches):
            return _reply("unsupported", "A passage contradicts the claim.", relied)
        return _reply("supported", "The passages state the claim.", relied)

    def _matches(self, claim_words: set[str], evidence: Sequence[SourceBlock]) -> list[SourceBlock]:
        if not claim_words:
            return []
        return [
            source
            for source in evidence
            if len(claim_words & _words(source.text)) / len(claim_words) >= self.match_ratio
        ]


def _reply(verdict: str, reason: str, relied: list[str]) -> str:
    return json.dumps({"verdict": verdict, "reason": reason, "relied_on_source_ids": relied})


__all__ = ["CLAIM_SOURCE_ID", "VerifierResponder"]
