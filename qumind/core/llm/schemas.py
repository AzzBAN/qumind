"""Gateway request inputs, results, and the (untrusted) OpenAI-compatible wire responses.

Wire models ignore unknown fields, as servers add their own, but every field the gateway
reads is validated: types, non-negative token counts, finite floats, at least one choice.
"""

from dataclasses import dataclass
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

type MessageRole = Literal["system", "user", "assistant"]
type ResponseFormatType = Literal["text", "json_object", "json_schema"]


# --- request inputs -------------------------------------------------------------------


class ChatMessage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    role: MessageRole
    content: str


class JsonSchemaFormat(BaseModel):
    """``response_format.json_schema`` for JSON-schema-constrained decoding."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    name: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    schema_: dict[str, JsonValue] = Field(alias="schema")
    strict: bool = True


class ResponseFormat(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    type: ResponseFormatType
    json_schema: JsonSchemaFormat | None = None

    @model_validator(mode="after")
    def _schema_matches_type(self) -> Self:
        if (self.type == "json_schema") != (self.json_schema is not None):
            msg = "json_schema is required for, and only allowed with, type 'json_schema'"
            raise ValueError(msg)
        return self


# --- results --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ChatCompletion:
    """First choice of a chat completion. ``model`` is the configured model name."""

    content: str
    finish_reason: str | None
    model: str
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True, slots=True)
class Embeddings:
    """Vectors in input order. ``model`` is the configured embedding model name."""

    model: str
    vectors: tuple[tuple[float, ...], ...]

    @property
    def dimensions(self) -> int | None:
        return len(self.vectors[0]) if self.vectors else None


# --- wire responses (untrusted) -------------------------------------------------------


class _Wire(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", allow_inf_nan=False)


class TokenUsage(_Wire):
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)


class WireResponse(_Wire):
    usage: TokenUsage | None = None


class _WireMessage(_Wire):
    content: str | None = None


class _WireChoice(_Wire):
    message: _WireMessage
    finish_reason: str | None = None


class ChatCompletionResponse(WireResponse):
    choices: list[_WireChoice] = Field(min_length=1)


class _WireEmbedding(_Wire):
    index: int = Field(ge=0)
    embedding: list[float] = Field(min_length=1)


class EmbeddingResponse(WireResponse):
    data: list[_WireEmbedding]
