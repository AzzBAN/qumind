"""One task's generation call and the first two checks (spec §6.8 block 2, D35, D41, D42).

``Generator.generate`` sends one ``generator``-style call per task (the job's ``model_role``):

1. The prompt is a Qumind-owned versioned file selected by the committed bundle manifest
   (``prompts/manifest.yaml``). The bundle also lists the ``core/grounding`` verify prompt
   that inline verification sends, and construction refuses a manifest whose own ref or
   included ref differs from the code's pins (plan B26, D41).
2. The task's chunks are code-built source blocks labelled ``S1..Sn`` (plan B25; chunk UUIDs
   never reach the model). The client's instruction, already sanitized, sits in one code-built
   ``<task>`` block; the client's normalized schema appears in the user turn and inside the
   reply format. Nothing the client sent reaches the system message.
3. The reply format is an envelope ``{"items": [...]}`` with at most ``count`` items, each
   ``{"data": <client schema>, "cited_source_ids": [<shown labels>, at least one]}``. The
   envelope is validated strictly (at most 2 repairs, then ``StructuredOutputError``), the
   items leniently (plan B21): each one is screened alone.
4. ``max_tokens`` is ``max_output_tokens_per_result`` times ``count`` plus a fixed envelope
   allowance.

``screen_items`` applies the checks in the rules' order and drops, never fixes, a failing
item: ``schema_invalid`` (the item is not ``{data, cited_source_ids}`` or ``data`` breaks the
client schema), then ``uncited`` (no citation) and ``citation_outside_context`` (any citation
names a label that was not shown, including a mix of shown and unknown labels; D42). Unknown
labels are never silently stripped, so a kept item cites only its task's chunks. Logs carry
counts only.
"""

import json
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, create_model
from pydantic.config import JsonDict

from qumind.core.config import ModelRole
from qumind.core.grounding.schemas import evidence_labels
from qumind.core.llm.client_schema import ClientSchema, validate_item
from qumind.core.llm.errors import PromptFileInvalid
from qumind.core.llm.gateway import ModelGateway
from qumind.core.llm.prompt_manifest import MANIFEST_FILE, PromptManifest
from qumind.core.llm.prompts import PromptLibrary, SourceText, TaskText
from qumind.core.llm.structured import generate_structured
from qumind.core.llm.usage import UsageRecorder
from qumind.core.observability import get_logger
from qumind.core.retrieval.schemas import RetrievedChunk
from qumind.pipelines.grounded_generation.config import DEFAULT_MAX_OUTPUT_TOKENS_PER_RESULT
from qumind.pipelines.grounded_generation.schemas import RejectionReason

__all__ = [
    "PROMPT_VERSION",
    "REPLY_ENVELOPE_TOKENS",
    "Candidate",
    "Generator",
    "Rejection",
    "Screened",
    "generation_max_tokens",
    "screen_items",
]

PROMPT_PACKAGE: Final = "qumind.pipelines.grounded_generation"
PROMPT_NAME: Final = "generate"
# Must equal the manifest's ref: bumping the bundle is a reviewed code change (and an eval run).
PROMPT_VERSION: Final = "grounded_generation.v2"
# The code-chosen key of the task block; the client's task_key never reaches the model.
TASK_BLOCK_KEY: Final = "task"
# Output tokens for the reply's envelope ({"items": [...]}) beyond the per-result budget.
REPLY_ENVELOPE_TOKENS: Final = 64
DATA_FIELD: Final = "data"
CITED_FIELD: Final = "cited_source_ids"
ITEM_FIELDS: Final = frozenset({DATA_FIELD, CITED_FIELD})
ITEMS_DESCRIPTION: Final = "The results, at most the number asked for"

_log = get_logger(__name__)


class GenerationReply(BaseModel):
    """The strict envelope; ``items`` stay raw JSON until ``screen_items`` checks each one."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    items: list[Any] = Field(description=ITEMS_DESCRIPTION)


@dataclass(frozen=True, slots=True)
class Candidate:
    """An item that passed the schema and citation checks."""

    index: int
    data: dict[str, Any]
    chunk_ids: tuple[uuid.UUID, ...]


@dataclass(frozen=True, slots=True)
class Rejection:
    index: int
    reason: RejectionReason


@dataclass(frozen=True, slots=True)
class Screened:
    candidates: tuple[Candidate, ...]
    rejections: tuple[Rejection, ...]


def generation_max_tokens(count: int, per_result: int) -> int:
    return per_result * count + REPLY_ENVELOPE_TOKENS


def reply_model(count: int, labels: Sequence[str], schema: ClientSchema) -> type[GenerationReply]:
    """``GenerationReply`` whose JSON Schema (for constrained decoding) bounds ``items`` to
    ``count`` and describes each item with the client's normalized schema and the shown
    labels. Validation of each item stays lenient; only the envelope and the bound are strict.
    """
    item_schema: JsonDict = {
        "type": "object",
        "properties": {
            DATA_FIELD: schema.json_schema,
            CITED_FIELD: {
                "type": "array",
                "items": {"type": "string", "enum": list(labels)},
                "minItems": 1,
            },
        },
        "required": [DATA_FIELD, CITED_FIELD],
        "additionalProperties": False,
    }

    def describe_items(field_schema: JsonDict) -> None:
        field_schema["items"] = item_schema

    field = Field(max_length=count, description=ITEMS_DESCRIPTION, json_schema_extra=describe_items)
    return create_model(
        GenerationReply.__name__,  # also the response_format name: stable across tasks
        __base__=GenerationReply,
        __module__=__name__,
        items=(list[Any], field),
    )


class Generator:
    def __init__(
        self,
        *,
        verifier_prompt_version: str,
        prompts: PromptLibrary | None = None,
        manifest: PromptManifest | None = None,
        max_output_tokens_per_result: int = DEFAULT_MAX_OUTPUT_TOKENS_PER_RESULT,
    ) -> None:
        bundle = manifest or PromptManifest.from_package(PROMPT_PACKAGE)
        if bundle.ref != PROMPT_VERSION or bundle.included_refs != (verifier_prompt_version,):
            raise PromptFileInvalid(MANIFEST_FILE, reason="bundle_mismatch")
        library = prompts or PromptLibrary.from_package(PROMPT_PACKAGE)
        self._prompt = bundle.resolve(library)[PROMPT_NAME]
        self._per_result = max_output_tokens_per_result

    @property
    def prompt_version(self) -> str:
        return PROMPT_VERSION

    async def generate(
        self,
        gateway: ModelGateway,
        *,
        role: ModelRole,
        recorder: UsageRecorder,
        instruction: str,
        schema: ClientSchema,
        chunks: Sequence[RetrievedChunk],
        count: int,
    ) -> Screened:
        """Generate up to ``count`` items from ``chunks`` only and screen them."""
        labels = dict(zip(evidence_labels(len(chunks)), (c.chunk_id for c in chunks), strict=True))
        rendered = self._prompt.render(
            {
                "count": count,
                "result_schema": _schema_text(schema),
                "source_ids": ", ".join(labels),
            },
            sources=[
                SourceText(id=label, text=c.text) for label, c in zip(labels, chunks, strict=True)
            ],
            task=TaskText(key=TASK_BLOCK_KEY, text=instruction),
        )
        reply = await generate_structured(
            gateway,
            reply_model(count, tuple(labels), schema),
            rendered.messages,
            role,
            recorder=recorder,
            max_tokens=generation_max_tokens(count, self._per_result),
            schema_placement="user",  # the reply schema holds client text: never in system
        )
        return screen_items(reply.items, schema, labels)


def screen_items(
    items: Sequence[object], schema: ClientSchema, labels: Mapping[str, uuid.UUID]
) -> Screened:
    """Schema check, then citation check, per item in reply order (see the module doc)."""
    candidates: list[Candidate] = []
    rejections: list[Rejection] = []
    for index, raw in enumerate(items):
        shape = _item_shape(raw)
        if shape is None or validate_item(schema, shape[0]) is not None:
            rejections.append(Rejection(index, "schema_invalid"))
            continue
        data, cited = shape
        if not cited:
            rejections.append(Rejection(index, "uncited"))
            continue
        if any(c not in labels for c in cited):
            rejections.append(Rejection(index, "citation_outside_context"))
            continue
        known = tuple(dict.fromkeys(labels[c] for c in cited))
        candidates.append(Candidate(index, data, known))
    _log.debug(
        "generation_items_screened",
        item_count=len(items),
        kept_count=len(candidates),
        rejected_count=len(rejections),
    )
    return Screened(tuple(candidates), tuple(rejections))


def _item_shape(raw: object) -> tuple[dict[str, Any], tuple[str, ...]] | None:
    """``(data, cited labels)`` when ``raw`` is ``{data: {...}, cited_source_ids?: [str]}``;
    otherwise ``None``. Whether ``data`` fits the client schema is ``validate_item``'s call."""
    if not isinstance(raw, dict) or not raw.keys() <= ITEM_FIELDS:
        return None
    data = raw.get(DATA_FIELD)
    cited = raw.get(CITED_FIELD, [])
    if not isinstance(data, dict) or not isinstance(cited, list):
        return None
    if not all(isinstance(c, str) for c in cited):
        return None
    return data, tuple(cited)


def _schema_text(schema: ClientSchema) -> str:
    return json.dumps(schema.json_schema, ensure_ascii=False, sort_keys=True)
