"""Topic values: the extractor's reply schemas and output, and the merge's inputs and results
(spec §6.5 steps 4-5).

The reply models are what the ``topic_extractor`` role is asked to produce (JSON-schema
constrained decoding where the server supports it, always validated). ``topics_reply_model``
builds the one sent for a call: its JSON Schema offers only the ordinals of the chunks shown.
Chunk ordinals in a reply are still unverified: validation accepts any integer, and the
extractor checks them against the chunks the model was shown.
"""

import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from types import GenericAlias
from typing import Annotated, Any, Final

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints, create_model
from pydantic.config import JsonDict

MIN_TOPICS: Final = 3
MAX_TOPICS: Final = 10
MAX_LABEL_CHARS: Final = 120
MAX_DESCRIPTION_CHARS: Final = 400
REPLY_MODEL_CACHE_SIZE: Final = 64
CHUNK_ORDINALS_DESCRIPTION: Final = "Ids of the source blocks that cover this topic"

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
    chunk_ordinals: list[int] = Field(min_length=1, description=CHUNK_ORDINALS_DESCRIPTION)


class WindowTopics(BaseModel):
    """Reply for one window of a long document (1 to 10 topics)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    topics: list[ModelTopic] = Field(min_length=1, max_length=MAX_TOPICS)


class DocumentTopics(WindowTopics):
    """Reply for a document extracted in a single call (3 to 10 topics)."""

    topics: list[ModelTopic] = Field(min_length=MIN_TOPICS, max_length=MAX_TOPICS)


@lru_cache(maxsize=REPLY_MODEL_CACHE_SIZE)
def topics_reply_model(base: type[WindowTopics], ordinals: tuple[int, ...]) -> type[WindowTopics]:
    """``base`` whose JSON Schema offers only ``ordinals`` (the chunks shown) as chunk ids.

    With constrained decoding the model then cannot cite a chunk it was not shown; without
    it, a model that numbers its topics instead of citing source ids loses those topics, and
    a short document can fail with ``too_few_topics``. Only the schema changes: validation
    still accepts any integer, and the extractor drops unshown ordinals as before. The topic
    count bounds and the reply-format name are those of ``base``.
    """
    if not ordinals:
        msg = "a reply model needs at least one chunk ordinal"
        raise ValueError(msg)
    topic_model = create_model(
        ModelTopic.__name__,
        __base__=ModelTopic,
        __module__=__name__,
        chunk_ordinals=(
            list[int],
            Field(
                min_length=1,
                description=CHUNK_ORDINALS_DESCRIPTION,
                json_schema_extra=_ordinal_enum(ordinals),
            ),
        ),
    )
    # Built at runtime (``list[<topic model>]``), so it is typed ``Any`` for create_model.
    topics_type: Any = GenericAlias(list, (topic_model,))
    return create_model(
        base.__name__,  # also the response_format name: stable across ordinal sets
        __base__=base,
        __module__=__name__,
        topics=(topics_type, base.model_fields["topics"]),
    )


def _ordinal_enum(ordinals: tuple[int, ...]) -> Callable[[JsonDict], None]:
    def set_items(schema: JsonDict) -> None:
        allowed: list[JsonValue] = [*ordinals]  # a fresh list per schema: callers may mutate it
        schema["items"] = {"type": "integer", "enum": allowed}
        schema["maxItems"] = len(ordinals)

    return set_items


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
