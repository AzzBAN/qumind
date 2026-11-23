"""Grounding verification values and the verifier's reply schema (spec §6.8)."""

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from types import GenericAlias
from typing import Any, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator
from pydantic.config import JsonDict, JsonValue

__all__ = [
    "EVIDENCE_LABEL_PREFIX",
    "REASON_MAX_CHARS",
    "ClaimVerdict",
    "Evidence",
    "Verdict",
    "VerifierReply",
    "evidence_labels",
    "verifier_reply_model",
]

# Spec §6.8: the returned reason is at most 300 characters.
REASON_MAX_CHARS: Final = 300
# Evidence blocks are labelled S1..Sn (plan B25); chunk UUIDs never reach the model.
EVIDENCE_LABEL_PREFIX: Final = "S"
# One reply model per evidence count; the pipeline caps chunks per item well below this.
REPLY_MODEL_CACHE_SIZE: Final = 128
RELIED_ON_DESCRIPTION: Final = "IDs of the evidence source blocks the verdict rests on"
# Sent back to the model in the repair turn: it names the rule, never the reply's values.
SUPPORTED_NEEDS_SOURCE: Final = (
    "a supported verdict must list at least one evidence id in relied_on_source_ids"
)


class Verdict(StrEnum):
    """``supported``: the evidence entails the claim. ``unsupported``: it contradicts it.
    ``insufficient``: it does neither."""

    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    INSUFFICIENT = "insufficient"


@dataclass(frozen=True, slots=True)
class Evidence:
    """One chunk the verifier may read: its ID (never shown to the model) and its text."""

    chunk_id: uuid.UUID
    text: str


@dataclass(frozen=True, slots=True)
class ClaimVerdict:
    """The checked result. ``reason`` is sanitized, capped, untrusted model text, never acted
    on; ``relied_on_chunk_ids`` is a subset of the evidence IDs, in the order the model gave."""

    verdict: Verdict
    reason: str
    relied_on_chunk_ids: tuple[uuid.UUID, ...]


class VerifierReply(BaseModel):
    """What the ``verifier`` role must return. Source IDs are the short labels it was shown.

    A ``supported`` verdict must name at least one source it rests on; a reply that does not
    is invalid output (repaired, then ``StructuredOutputError``), never silently downgraded.
    Use ``verifier_reply_model(n)`` for a call: it also limits the IDs to the labels shown.

    ``reason`` comes before ``verdict`` on purpose: constrained decoding emits the keys in
    schema order, so the model states its reasoning first and the verdict follows from it. With
    the verdict first, a small model commits to one and then writes a reason that argues
    against it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    reason: str = Field(description="One or two short sentences explaining the verdict")
    verdict: Verdict = Field(description="supported, unsupported, or insufficient")
    relied_on_source_ids: list[str] = Field(description=RELIED_ON_DESCRIPTION)

    @model_validator(mode="after")
    def _supported_names_a_source(self) -> Self:
        if self.verdict is Verdict.SUPPORTED and not self.relied_on_source_ids:
            raise ValueError(SUPPORTED_NEEDS_SOURCE)
        return self


def evidence_labels(count: int) -> tuple[str, ...]:
    """``S1..S<count>``: the labels of ``count`` evidence blocks, in order."""
    return tuple(f"{EVIDENCE_LABEL_PREFIX}{n}" for n in range(1, count + 1))


@lru_cache(maxsize=REPLY_MODEL_CACHE_SIZE)
def verifier_reply_model(evidence_count: int) -> type[VerifierReply]:
    """``VerifierReply`` whose ``relied_on_source_ids`` items are ``Literal["S1", ..., "Sn"]``.

    The JSON Schema sent for constrained decoding then offers only the labels shown, and any
    other label fails validation (and goes through the repair loop). Cached per count, so a
    count builds its model once.
    """
    if evidence_count < 1:
        msg = "a reply model needs at least one evidence label"
        raise ValueError(msg)
    labels = evidence_labels(evidence_count)
    # Built at runtime (``list[Literal[*labels]]``), so it is typed ``Any`` for create_model.
    relied_on_type: Any = GenericAlias(list, (Literal.__getitem__(labels),))
    field = Field(description=RELIED_ON_DESCRIPTION, json_schema_extra=_label_enum(labels))
    return create_model(
        VerifierReply.__name__,  # also the response_format name: stable across counts
        __base__=VerifierReply,
        __module__=__name__,
        relied_on_source_ids=(relied_on_type, field),
    )


def _label_enum(labels: tuple[str, ...]) -> Callable[[JsonDict], None]:
    """Make the items schema ``{"type": "string", "enum": [...]}`` for every count: Pydantic
    emits ``const`` for a single label, and ``enum`` is the form every constrained-decoding
    backend handles."""

    def set_items(schema: JsonDict) -> None:
        allowed: list[JsonValue] = [*labels]  # a fresh list per schema: callers may mutate it
        schema["items"] = {"type": "string", "enum": allowed}

    return set_items
