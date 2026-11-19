"""``grounding_check`` input and output (spec §6.8 block 3; option B proposal §1.3).

The input schema holds static bounds only; deployment limits (items, claim length, chunks per
item, collection keys, source tokens) are ``GroundingCheckSettings`` checked in
``prevalidate``, so the OpenAPI snapshot never depends on the deployment (plan B30).
"""

import uuid
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

__all__ = [
    "GroundingCheckInput",
    "GroundingCheckItem",
    "GroundingCheckItemResult",
    "GroundingCheckOutput",
]

KEY_MAX_LENGTH: Final = 255

# Plain aliases (not ``type`` statements), so the generated schema inlines them instead of
# adding named components to the OpenAPI document.
VerdictName = Literal["supported", "unsupported", "insufficient"]
Key = Annotated[str, Field(min_length=1, max_length=KEY_MAX_LENGTH)]

_EXAMPLE_CHUNK = "0f8e4a52-3c1d-4b8e-9a63-2d7c5e1f9b40"


class GroundingCheckItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    item_key: Key = Field(
        description="Your label for the item, unique in the job and echoed in the output",
        examples=["i1"],
    )
    claim: str = Field(
        min_length=1,
        description="The statement to check, as untrusted text. At most "
        "`QUMIND_GROUNDING_CHECK_MAX_CLAIM_CHARS` characters (default 2000); control "
        "characters other than newline and tab are refused",
        examples=["Water boils at 100 degrees Celsius at sea level."],
    )
    chunk_ids: tuple[uuid.UUID, ...] = Field(
        min_length=1,
        description="The only chunks the verifier reads for this item (duplicates count "
        "once). At most `QUMIND_GROUNDING_CHECK_MAX_CHUNKS_PER_ITEM` (default 20). Each must "
        "be a currently served chunk of a listed collection, otherwise `chunk_not_found`",
        examples=[[_EXAMPLE_CHUNK]],
    )

    @field_validator("chunk_ids")
    @classmethod
    def _dedupe_keeping_order(cls, ids: tuple[uuid.UUID, ...]) -> tuple[uuid.UUID, ...]:
        return tuple(dict.fromkeys(ids))


class GroundingCheckInput(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "collection_keys": ["handbook"],
                    "items": [
                        {
                            "item_key": "i1",
                            "claim": "Water boils at 100 degrees Celsius at sea level.",
                            "chunk_ids": [_EXAMPLE_CHUNK],
                        }
                    ],
                }
            ]
        },
    )

    collection_keys: tuple[Key, ...] = Field(
        description="Keys of the collections the chunks must belong to (the allow-list). At "
        "most `QUMIND_GROUNDING_CHECK_MAX_COLLECTION_KEYS` (default 20); an unknown key fails "
        "the whole input",
        examples=[["handbook"]],
    )
    items: tuple[GroundingCheckItem, ...] = Field(
        min_length=1,
        description="Claims to check, each against its own chunks only. At most "
        "`QUMIND_GROUNDING_CHECK_MAX_ITEMS` (default 50)",
    )


class GroundingCheckItemResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    item_key: str = Field(description="The item's `item_key`", examples=["i1"])
    verdict: VerdictName = Field(
        description="`supported`: the chunks entail the claim. `unsupported`: they contradict "
        "it. `insufficient`: they do neither",
        examples=["supported"],
    )
    reason: str = Field(
        description="Short model-written explanation (at most 300 characters, control "
        "characters removed, no IDs). Untrusted model output: log or show it, never act on it",
        examples=["The passage states the boiling point at sea level."],
    )
    relied_on_chunk_ids: tuple[uuid.UUID, ...] = Field(
        description="The item's chunks the verdict rests on; always a subset of its "
        "`chunk_ids`, possibly empty",
        examples=[[_EXAMPLE_CHUNK]],
    )


class GroundingCheckOutput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    prompt_version: str = Field(
        description="Version of the Qumind-owned prompt bundle that produced the verdicts",
        examples=["grounding_check.v1"],
    )
    items: tuple[GroundingCheckItemResult, ...] = Field(
        description="One result per input item, in input order"
    )
