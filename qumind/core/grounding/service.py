"""Verify one claim against its own evidence through the ``verifier`` role (spec §6.8, D35).

``GroundingVerifier.verify`` is the routine every verifying pipeline shares:

1. The prompt is a Qumind-owned versioned file (``prompts/verify_claim.vN.md.j2``) selected by
   the committed bundle manifest; ``prompt_version`` is the bundle ref recorded in job output.
2. The model sees only the evidence it is given, as code-built source blocks labelled
   ``S1..Sn`` (plan B25; chunk UUIDs never reach the model), and the claim in its own source
   block. Both are untrusted data: the safety preamble covers them, and neither can open or
   close a block.
3. The reply is structured output (constrained decoding when the role supports it, Pydantic
   validation always, at most 2 repairs). ``verdict`` is an enum. The reply model is built
   per evidence count: ``relied_on_source_ids`` may hold only the labels shown, and a
   ``supported`` verdict must name at least one. Either violation is invalid output that
   goes through the repair loop; a verdict is never downgraded.
4. ``relied_on_source_ids`` is mapped back to chunk IDs. Any label the model was not shown for
   this claim is dropped again (a second safeguard behind the schema), so the result is
   always a subset of the evidence.
5. ``reason`` is untrusted model text: NFC, control and format characters removed, IDs
   and labels (any case) redacted, delimiters neutralized, whitespace collapsed, and capped
   at 300 characters.

Gateway errors (``ModelUnavailable`` ...) and ``StructuredOutputError`` propagate unchanged.
Logs carry counts and the verdict only; never the claim, the evidence, or the reason.
"""

import re
import unicodedata
import uuid
from collections.abc import Mapping, Sequence
from typing import Final

from qumind.core.config import ModelRole
from qumind.core.grounding.errors import ClaimInvalid, ClaimRule
from qumind.core.grounding.schemas import (
    REASON_MAX_CHARS,
    ClaimVerdict,
    Evidence,
    evidence_labels,
    verifier_reply_model,
)
from qumind.core.llm.errors import PromptFileInvalid
from qumind.core.llm.gateway import ModelGateway
from qumind.core.llm.instruction import is_disallowed_character, normalize_text
from qumind.core.llm.prompt_manifest import MANIFEST_FILE, PromptManifest
from qumind.core.llm.prompts import PromptLibrary, SourceText, neutralize_source_tags
from qumind.core.llm.structured import generate_structured
from qumind.core.llm.usage import UsageRecorder
from qumind.core.observability import get_logger

__all__ = [
    "DEFAULT_VERIFIER_MAX_OUTPUT_TOKENS",
    "PROMPT_VERSION",
    "GroundingVerifier",
    "sanitize_claim",
    "sanitize_reason",
]

PROMPT_PACKAGE: Final = "qumind.core.grounding"
PROMPT_NAME: Final = "verify_claim"
# Must equal the manifest's ref: bumping the bundle is a reviewed code change (and an eval run).
PROMPT_VERSION: Final = "grounding_check.v1"
CLAIM_SOURCE_ID: Final = "claim"
DEFAULT_VERIFIER_MAX_OUTPUT_TOKENS: Final = 512
VERIFIER_TEMPERATURE: Final = 0.0
REDACTED_ID: Final = "[id]"
REDACTED_SOURCE: Final = "a source"
TRUNCATION_MARKER: Final = "..."

# Cc: controls (newline and tab included: the reason is one line). Cf: invisible format
# characters such as bidi overrides. Cs: lone surrogates.
_STRIPPED_CATEGORIES: Final = frozenset({"Cc", "Cf", "Cs"})
_UUID = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)

_log = get_logger(__name__)


class GroundingVerifier:
    def __init__(
        self,
        *,
        prompts: PromptLibrary | None = None,
        manifest: PromptManifest | None = None,
        max_output_tokens: int = DEFAULT_VERIFIER_MAX_OUTPUT_TOKENS,
    ) -> None:
        bundle = manifest or PromptManifest.from_package(PROMPT_PACKAGE)
        if bundle.ref != PROMPT_VERSION:
            raise PromptFileInvalid(MANIFEST_FILE, reason="bundle_mismatch")
        library = prompts or PromptLibrary.from_package(PROMPT_PACKAGE)
        self._prompt = bundle.resolve(library)[PROMPT_NAME]
        self._max_output_tokens = max_output_tokens

    @property
    def prompt_version(self) -> str:
        return PROMPT_VERSION

    async def verify(
        self,
        gateway: ModelGateway,
        claim: str,
        evidence: Sequence[Evidence],
        *,
        recorder: UsageRecorder,
    ) -> ClaimVerdict:
        """Judge ``claim`` against ``evidence`` only. ``claim`` should already be checked by
        ``sanitize_claim`` (or be Qumind-built text); it is neutralized again when rendered."""
        if not evidence:
            msg = "verify needs at least one evidence chunk"
            raise ValueError(msg)
        labels = dict(
            zip(evidence_labels(len(evidence)), (e.chunk_id for e in evidence), strict=True)
        )
        sources = [
            *(SourceText(id=label, text=e.text) for label, e in zip(labels, evidence, strict=True)),
            SourceText(id=CLAIM_SOURCE_ID, text=claim),
        ]
        rendered = self._prompt.render(
            {"evidence_ids": ", ".join(labels), "claim_id": CLAIM_SOURCE_ID}, sources=sources
        )
        reply = await generate_structured(
            gateway,
            verifier_reply_model(len(evidence)),
            rendered.messages,
            ModelRole.VERIFIER,
            recorder=recorder,
            max_tokens=self._max_output_tokens,
            temperature=VERIFIER_TEMPERATURE,
        )
        relied = tuple(dict.fromkeys(labels[s] for s in reply.relied_on_source_ids if s in labels))
        _log.debug(
            "claim_verified",
            prompt=PROMPT_VERSION,
            verdict=reply.verdict.value,
            evidence_count=len(evidence),
            relied_on_count=len(relied),
            dropped_reference_count=len(reply.relied_on_source_ids) - len(relied),
        )
        return ClaimVerdict(reply.verdict, sanitize_reason(reply.reason, labels), relied)


def sanitize_claim(text: str, *, max_chars: int) -> str:
    """A client claim ready for a source block, or ``ClaimInvalid``.

    NFC with ``\\n`` line endings; control characters other than newline and tab are refused;
    the length is counted before neutralizing, so the client sees the limit it was given.
    """
    normalized = normalize_text(text)
    if not normalized.strip():
        raise ClaimInvalid(ClaimRule.EMPTY)
    if any(is_disallowed_character(char) for char in normalized):
        raise ClaimInvalid(ClaimRule.INVALID_CHARACTER)
    if len(normalized) > max_chars:
        raise ClaimInvalid(ClaimRule.TOO_LONG)
    return neutralize_source_tags(normalized)


def sanitize_reason(text: str, labels: Mapping[str, uuid.UUID] | Sequence[str] = ()) -> str:
    """Model-written ``reason`` made safe to return: one line, no IDs, at most 300 chars.

    Source labels are redacted in any case (``S1`` and ``s1``), longest first, whole words only.
    """
    visible = "".join(
        " " if unicodedata.category(char) in _STRIPPED_CATEGORIES else char
        for char in unicodedata.normalize("NFC", text)
    )
    redacted = _UUID.sub(REDACTED_ID, visible)
    if labels:
        shown = sorted(labels, key=len, reverse=True)
        pattern = r"\b(?:" + "|".join(re.escape(label) for label in shown) + r")\b"
        redacted = re.sub(pattern, REDACTED_SOURCE, redacted, flags=re.IGNORECASE)
    collapsed = " ".join(neutralize_source_tags(redacted).split())
    if len(collapsed) <= REASON_MAX_CHARS:
        return collapsed
    return collapsed[: REASON_MAX_CHARS - len(TRUNCATION_MARKER)].rstrip() + TRUNCATION_MARKER
