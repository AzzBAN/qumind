"""``grounded_generation`` input and output (spec §6.8 block 2, D35, D37, D42; proposal §1.2).

The input schema holds static bounds only; deployment limits (tasks, chunks per task, counts,
instruction length, schema limits, source tokens, collection keys) are
``GroundedGenerationSettings`` checked in ``prevalidate``, so the OpenAPI snapshot never
depends on the deployment (plan B30). There is no field for a system prompt (O32): the client
supplies only ``instruction`` and ``schema``, and Qumind owns every system prompt.

The client's output schema travels as ``schema``. In Python it is ``output_schema``, because
``schema`` would shadow a ``BaseModel`` attribute; the model validates and serializes by the
public name only, so the stored job input and the webhook keep ``schema``.
"""

import uuid
from typing import Annotated, Any, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from qumind.core.llm.instruction import DEFAULT_MAX_INSTRUCTION_CHARS
from qumind.pipelines.grounded_generation.config import (
    DEFAULT_MAX_CHUNKS_PER_TASK,
    DEFAULT_MAX_COLLECTION_KEYS,
    DEFAULT_MAX_CONTEXT_TOKENS,
    DEFAULT_MAX_COUNT_PER_TASK,
    DEFAULT_MAX_TASKS,
    DEFAULT_MAX_TOTAL_COUNT,
    ENV_PREFIX,
)

__all__ = [
    "GroundedGenerationGrounding",
    "GroundedGenerationInput",
    "GroundedGenerationOutput",
    "GroundedGenerationRejection",
    "GroundedGenerationResult",
    "GroundedGenerationTask",
    "GroundedGenerationTaskResult",
    "GroundingStatus",
    "ModelRoleName",
    "RejectionReason",
    "VerificationMode",
]

KEY_MAX_LENGTH: Final = 255
_ENV: Final = ENV_PREFIX

# Plain aliases (not ``type`` statements), so the generated schema inlines them instead of
# adding named components to the OpenAPI document.
ModelRoleName = Literal["generator", "verifier"]
VerificationMode = Literal["required", "none"]
GroundingStatus = Literal["supported", "unverified"]
RejectionReason = Literal[
    "schema_invalid",
    "uncited",
    "citation_outside_context",
    "unsupported",
    "insufficient",
]
Key = Annotated[str, Field(min_length=1, max_length=KEY_MAX_LENGTH)]

_EXAMPLE_CHUNK = "0f8e4a52-3c1d-4b8e-9a63-2d7c5e1f9b40"
_EXAMPLE_TOPIC = "5b1c7e2a-9d4f-4a63-8e21-7c3f0a9b6d15"
_EXAMPLE_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {"statement": {"type": "string", "maxLength": 300}},
    "required": ["statement"],
}
_EXAMPLE_INSTRUCTION = "Write one short statement that the sources support."


class GroundedGenerationTask(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    task_key: Key = Field(
        description="Your label for the task, unique in the job and echoed in the output",
        examples=["t1"],
    )
    instruction: str = Field(
        min_length=1,
        description="What to produce, as untrusted text placed in a task block (never in a "
        f"system prompt). At most `{_ENV}MAX_INSTRUCTION_CHARS` characters (default "
        f"{DEFAULT_MAX_INSTRUCTION_CHARS}) after Unicode NFC normalization, counted together "
        "with the schema's `title` and `description` text; control characters other than "
        "newline and tab are refused. It cannot change the output envelope or the citation "
        "rule",
        examples=[_EXAMPLE_INSTRUCTION],
    )
    chunk_ids: tuple[uuid.UUID, ...] = Field(
        min_length=1,
        description="The only chunks the model reads for this task (duplicates count once). "
        f"At most `{_ENV}MAX_CHUNKS_PER_TASK` (default {DEFAULT_MAX_CHUNKS_PER_TASK}), and "
        f"their stored token counts within `{_ENV}MAX_CONTEXT_TOKENS` (default "
        f"{DEFAULT_MAX_CONTEXT_TOKENS}) less a safety margin. Each must be a currently served "
        "chunk of a listed collection, otherwise `chunk_not_found`",
        examples=[[_EXAMPLE_CHUNK]],
    )
    count: int = Field(
        ge=1,
        description=f"Results to request. At most `{_ENV}MAX_COUNT_PER_TASK` (default "
        f"{DEFAULT_MAX_COUNT_PER_TASK}) per task and `{_ENV}MAX_TOTAL_COUNT` (default "
        f"{DEFAULT_MAX_TOTAL_COUNT}) per job. Fewer may be returned; that is not a failure",
        examples=[3],
    )

    @field_validator("chunk_ids")
    @classmethod
    def _dedupe_keeping_order(cls, ids: tuple[uuid.UUID, ...]) -> tuple[uuid.UUID, ...]:
        return tuple(dict.fromkeys(ids))


class GroundedGenerationInput(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_by_alias=True,
        validate_by_name=False,
        serialize_by_alias=True,
        json_schema_extra={
            "examples": [
                {
                    "collection_keys": ["handbook"],
                    "schema": _EXAMPLE_SCHEMA,
                    "tasks": [
                        {
                            "task_key": "t1",
                            "instruction": _EXAMPLE_INSTRUCTION,
                            "chunk_ids": [_EXAMPLE_CHUNK],
                            "count": 3,
                        }
                    ],
                    "model_role": "generator",
                    "verification": "required",
                }
            ]
        },
    )

    collection_keys: tuple[Key, ...] = Field(
        description="Keys of the collections the chunks must belong to (the allow-list). At "
        f"most `{_ENV}MAX_COLLECTION_KEYS` (default {DEFAULT_MAX_COLLECTION_KEYS}); an "
        "unknown key fails the whole input",
        examples=[["handbook"]],
    )
    output_schema: dict[str, Any] = Field(
        alias="schema",
        description="A restricted JSON Schema describing ONE result. Root `type: object`; "
        "every node names one `type` (`object`, `array`, `string`, `integer`, `number`, "
        "`boolean`); other allowed keywords: `properties`, `required`, `items`, `enum`, "
        "`const`, `minimum`, `maximum`, `minLength`, `maxLength`, `minItems`, `maxItems`, "
        "`title`, `description`, and `additionalProperties: false`. Size, depth and node "
        f"counts are capped (`{_ENV}MAX_SCHEMA_*`). Anything else is refused with "
        "`schema_not_allowed` and the JSON path of the first violation. Qumind adds "
        "`additionalProperties: false` to every object and keeps its own citation field "
        "outside this schema",
        examples=[_EXAMPLE_SCHEMA],
    )
    tasks: tuple[GroundedGenerationTask, ...] = Field(
        min_length=1,
        description="Units of work, each generated from its own chunks only. At most "
        f"`{_ENV}MAX_TASKS` (default {DEFAULT_MAX_TASKS})",
    )
    model_role: ModelRoleName = Field(
        default="generator",
        description="Which configured model runs the tasks: `generator` or `verifier`. Model "
        "names stay in server configuration",
        examples=["generator"],
    )
    verification: VerificationMode = Field(
        default="required",
        description="`required`: each result is checked by the `verifier` against its cited "
        "chunks, and results not judged supported are rejected. `none`: results are returned "
        "with `grounding.status: unverified`",
        examples=["required"],
    )


class GroundedGenerationGrounding(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    status: GroundingStatus = Field(
        description="`supported`: the verifier judged the result entailed by its cited chunks. "
        "`unverified`: the job ran with `verification: none`",
        examples=["supported"],
    )


class GroundedGenerationResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    data: dict[str, Any] = Field(
        description="One result; valid against the job's `schema`. Untrusted model output",
        examples=[{"statement": "Water boils at 100 degrees Celsius at sea level."}],
    )
    source_chunk_ids: tuple[uuid.UUID, ...] = Field(
        min_length=1,
        description="The chunks the result cites; always a non-empty subset of its task's "
        "`chunk_ids`",
        examples=[[_EXAMPLE_CHUNK]],
    )
    topic_ids: tuple[uuid.UUID, ...] = Field(
        description="Canonical topics linked to the cited chunks, derived by Qumind from the "
        "database (never from model output)",
        examples=[[_EXAMPLE_TOPIC]],
    )
    document_keys: tuple[str, ...] = Field(
        min_length=1,
        description="Keys of the documents the cited chunks belong to, derived by Qumind; "
        "never empty, because every result cites at least one chunk",
        examples=[["doc-1"]],
    )
    grounding: GroundedGenerationGrounding = Field(
        description="Whether the result was verified against its cited chunks"
    )


class GroundedGenerationRejection(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    index: int = Field(
        ge=0,
        description="Zero-based position of the item in the model's reply for this task",
        examples=[2],
    )
    reason: RejectionReason = Field(
        description="`schema_invalid`: the item does not fit the schema. `uncited`: it cites "
        "no source. `citation_outside_context`: it cites any source outside its task (including "
        "a mix of shown and unknown labels). `unsupported`: the verifier judged it contradicted "
        "by its cited chunks (`unsupported`). `insufficient`: the verifier judged the cited "
        "chunks insufficient to support it (`insufficient`)",
        examples=["uncited"],
    )


class GroundedGenerationTaskResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    task_key: str = Field(description="The task's `task_key`", examples=["t1"])
    requested: int = Field(ge=1, description="The task's `count`", examples=[3])
    returned: int = Field(
        ge=0,
        description="Results returned; never above `requested`, and may be below it, which is "
        "not a failure",
        examples=[2],
    )
    results: tuple[GroundedGenerationResult, ...] = Field(
        description="Results that passed every check; failed items are never returned"
    )
    rejected: tuple[GroundedGenerationRejection, ...] = Field(
        description="Items dropped by a check, each with its reason code"
    )

    @model_validator(mode="after")
    def _returned_counts_results(self) -> Self:
        if self.returned != len(self.results):
            msg = "returned must equal the number of results"
            raise ValueError(msg)
        if self.returned > self.requested:
            msg = "returned must not exceed requested"
            raise ValueError(msg)
        return self


class GroundedGenerationOutput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    prompt_version: str = Field(
        description="Version of the Qumind-owned prompt bundle that produced the output, "
        "including the verification prompt",
        examples=["grounded_generation.v1"],
    )
    tasks: tuple[GroundedGenerationTaskResult, ...] = Field(
        description="One entry per input task, in input order"
    )
