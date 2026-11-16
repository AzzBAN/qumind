"""Topic extraction values: the model's reply schemas and the extractor's output (spec §6.5).

The reply models are what the ``topic_extractor`` role is asked to produce (JSON-schema
constrained decoding where the server supports it, always validated). Chunk ordinals in a
reply are unverified: the extractor checks them against the chunks the model was shown.
"""

from dataclasses import dataclass
from typing import Annotated, Final

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

MIN_TOPICS: Final = 3
MAX_TOPICS: Final = 10
MAX_LABEL_CHARS: Final = 120
MAX_DESCRIPTION_CHARS: Final = 400

_Label = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_LABEL_CHARS)
]
_Description = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_DESCRIPTION_CHARS)
]


@dataclass(frozen=True, slots=True)
class ChunkText:
    """One chunk as the extractor sees it: its ordinal in the document and its text."""

    ordinal: int
    text: str


class ModelTopic(BaseModel):
    """One topic as the model reports it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: _Label = Field(description="Short noun phrase naming the topic")
    description: _Description = Field(description="One or two sentences saying what it covers")
    chunk_ordinals: list[int] = Field(
        min_length=1, description="Ids of the source blocks that cover this topic"
    )


class WindowTopics(BaseModel):
    """Reply for one window of a long document (1 to 10 topics)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    topics: list[ModelTopic] = Field(min_length=1, max_length=MAX_TOPICS)


class DocumentTopics(WindowTopics):
    """Reply for a document extracted in a single call (3 to 10 topics)."""

    topics: list[ModelTopic] = Field(min_length=MIN_TOPICS, max_length=MAX_TOPICS)


class ExtractedTopic(BaseModel):
    """A validated topic: every ordinal names a chunk of the document, sorted, no repeats."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str = Field(description="Short noun phrase naming the topic")
    description: str = Field(description="What the topic covers")
    chunk_ordinals: tuple[int, ...] = Field(description="Ordinals of the chunks covering it")


@dataclass(frozen=True, slots=True)
class TopicExtraction:
    """Result for one document. ``prompt_ref`` (``name.vN``) goes into job output metadata."""

    topics: tuple[ExtractedTopic, ...]
    prompt_ref: str
    window_count: int
