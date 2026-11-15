"""Source-block parsing and JSON-schema-driven synthesis used by the fake model server."""

import uuid
from typing import Annotated, Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from tests.fakes.responders import (
    ChatMessage,
    ChatRequest,
    ResponseMode,
    SchemaResponder,
    SchemaSynthesisError,
    SourceBlock,
    parse_source_blocks,
    synthesize_instance,
)

CHUNK_A = "6f1c2f4e-0000-4000-8000-00000000000a"
CHUNK_B = "6f1c2f4e-0000-4000-8000-00000000000b"
SOURCES = (
    SourceBlock(id=CHUNK_A, text="Fotosintesis terjadi di kloroplas. Prosesnya butuh cahaya."),
    SourceBlock(id=CHUNK_B, text="Respirasi sel menghasilkan energi."),
)


class Choice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: Literal["a", "b", "c"]
    text: str = Field(min_length=3, max_length=40)


class TrueFalse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["true_false"]
    correct_answer: bool


class MultiChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["multiple_choice"]
    options: list[Choice] = Field(min_length=2, max_length=6)


class Item(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: uuid.UUID
    body: Annotated[TrueFalse | MultiChoice, Field(discriminator="kind")]
    level: Literal["easy", "medium", "hard"]
    score: int = Field(ge=1, le=5)
    weight: float = Field(gt=0, lt=1)
    note: str | None = None
    tags: set[str] = Field(min_length=2)
    pair: tuple[int, str]
    source_chunk_ids: list[uuid.UUID] = Field(min_length=1)


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[Item] = Field(min_length=2, max_length=3)
    labels: dict[str, int]


def test_parse_source_blocks_extracts_ids_and_text_in_order() -> None:
    text = (
        "Answer only from sources.\n"
        '<source id="c1">First text.</source>\n'
        "noise\n"
        '<source id="c2" path="a/b">Second\nline.</source>'
    )

    blocks = parse_source_blocks(text)

    assert blocks == (
        SourceBlock(id="c1", text="First text."),
        SourceBlock(id="c2", text="Second\nline."),
    )


def test_synthesize_instance_is_valid_for_a_nested_pydantic_schema() -> None:
    schema = Batch.model_json_schema()

    instance = synthesize_instance(schema, SOURCES)

    batch = Batch.model_validate(instance)
    assert len(batch.items) == 2
    assert {str(c) for c in batch.items[0].source_chunk_ids} == {CHUNK_A, CHUNK_B}


def test_synthesize_instance_is_deterministic() -> None:
    schema = Batch.model_json_schema()

    assert synthesize_instance(schema, SOURCES) == synthesize_instance(schema, SOURCES)


def test_synthesize_instance_uses_source_text_for_strings() -> None:
    schema = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}

    instance = synthesize_instance(schema, SOURCES)

    assert instance == {"text": "Fotosintesis terjadi di kloroplas."}


def test_synthesize_instance_cites_plain_string_source_ids() -> None:
    schema = {
        "type": "object",
        "properties": {
            "chunk_id": {"type": "string"},
            "source_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 1},
        },
        "required": ["chunk_id", "source_ids"],
    }

    instance = synthesize_instance(schema, SOURCES)

    assert instance == {"chunk_id": CHUNK_A, "source_ids": [CHUNK_A]}


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        ({"const": 7}, 7),
        ({"enum": ["x", "y"]}, "x"),
        ({"type": "null"}, None),
        ({"type": ["null", "boolean"]}, True),
        ({"type": "integer", "exclusiveMinimum": 3, "maximum": 9}, 4),
        ({"type": "integer", "maximum": -2}, -2),
        ({"type": "number", "minimum": 0.5}, 0.5),
        ({"type": "string", "format": "date-time"}, "2026-01-01T00:00:00Z"),
        ({"type": "string", "format": "date"}, "2026-01-01"),
        ({"type": "string", "minLength": 20, "maxLength": 20}, "fake text" + "x" * 11),
        ({"type": "object", "additionalProperties": {"type": "integer"}}, {}),
        ({"type": "array", "items": {"type": "integer"}, "maxItems": 0}, []),
        ({"allOf": [{"type": "integer", "minimum": 2}]}, 2),
    ],
)
def test_synthesize_instance_handles_schema_keywords(
    schema: dict[str, object], expected: object
) -> None:
    assert synthesize_instance(schema) == expected


def test_synthesize_instance_satisfies_unique_string_items() -> None:
    schema = TypeAdapter(set[str]).json_schema() | {"minItems": 3}

    instance = synthesize_instance(schema)

    assert len(set(instance)) == 3


def test_synthesize_instance_terminates_on_recursive_optional_schema() -> None:
    class Node(BaseModel):
        value: int
        child: "Node | None" = None
        children: list["Node"] = []

    instance = synthesize_instance(Node.model_json_schema())

    Node.model_validate(instance)


def test_synthesize_instance_fails_on_unresolvable_ref() -> None:
    with pytest.raises(SchemaSynthesisError, match="ref"):
        synthesize_instance({"$ref": "#/$defs/Missing"})


def test_synthesize_instance_fails_on_required_infinite_recursion() -> None:
    schema = {
        "$defs": {
            "Loop": {
                "type": "object",
                "properties": {"next": {"$ref": "#/$defs/Loop"}},
                "required": ["next"],
            }
        },
        "$ref": "#/$defs/Loop",
    }

    with pytest.raises(SchemaSynthesisError, match="depth"):
        synthesize_instance(schema)


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (ResponseMode.JSON_OBJECT, "{}"),
        (ResponseMode.TEXT, "Fake reply from fake-generator: Fotosintesis terjadi di kloroplas."),
    ],
)
def test_schema_responder_without_schema(mode: ResponseMode, expected: str) -> None:
    request = ChatRequest(
        model="fake-generator",
        messages=(ChatMessage(role="user", content="x"),),
        mode=mode,
        schema=None,
        sources=SOURCES,
    )

    assert SchemaResponder()(request) == expected
