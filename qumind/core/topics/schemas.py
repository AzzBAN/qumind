"""Topic values: the extractor's reply schemas and output, and the merge's inputs and results
(spec §6.5 steps 4-5).

The reply models are what the ``topic_extractor`` role is asked to produce (JSON-schema
constrained decoding where the server supports it, always validated). Chunk ordinals in a
reply are unverified: the extractor checks them against the chunks the model was shown.
"""

import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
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


# --- collection merge (P1-33) ---------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TopicCandidate:
    """An extracted topic with its embedding, ready to merge into its collection."""

    label: str
    description: str
    embedding: tuple[float, ...]
    chunk_ordinals: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class EmbeddedTopics:
    """A document's candidates, all embedded by ``embedding_model`` (never mixed)."""

    embedding_model: str
    topics: tuple[TopicCandidate, ...]


@dataclass(frozen=True, slots=True)
class TopicMatch:
    """An existing canonical topic within merge distance of a candidate."""

    topic_id: uuid.UUID
    distance: float
    document_count: int
    created_at: datetime


@dataclass(frozen=True, slots=True)
class ResolvedTopicRow:
    """One requested ID found in the allowed collections, directly or through an alias."""

    requested_id: uuid.UUID
    canonical_id: uuid.UUID
    document_count: int


@dataclass(frozen=True, slots=True)
class TopicMergeResult:
    """``topic_ids`` holds the canonical topic of each candidate, in candidate order.

    ``created_count`` candidates made a new topic, ``linked_count`` joined an existing one,
    and ``folded_count`` existing topics were merged away (each leaves an alias).
    """

    topic_ids: tuple[uuid.UUID, ...]
    created_count: int
    linked_count: int
    folded_count: int


@dataclass(frozen=True, slots=True)
class TopicResolution:
    """Requested topic IDs mapped to canonical IDs within the allowed collections.

    ``unknown_ids`` (in request order) were not found: never existed, another namespace, or
    outside the allow-list, which callers cannot tell apart. ``orphaned_ids`` are canonical
    IDs whose ``document_count`` is 0 (A12: callers drop and report them).
    """

    canonical_ids: Mapping[uuid.UUID, uuid.UUID]
    unknown_ids: tuple[uuid.UUID, ...]
    orphaned_ids: frozenset[uuid.UUID]
