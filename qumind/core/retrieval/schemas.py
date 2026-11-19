"""Retrieval inputs and outputs (spec §6.6)."""

import uuid
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

__all__ = [
    "ChunksByIds",
    "RetrievalMetadata",
    "RetrievalScope",
    "RetrievedChunk",
    "RetrievedContext",
    "ServedChunk",
    "UsableTopics",
]

type StrategyName = Literal["full_scope", "coverage", "targeted"]


class RetrievalScope(BaseModel):
    """What a retrieval may read: one namespace, an explicit collection allow-list, one model.

    The allow-list is never widened: strategies read only these collections, and a collection
    that is not in ``namespace_id`` is reported as not found. ``path_prefix`` applies to every
    listed collection (spec §6.8). ``embedding_model`` is the active model; chunks embedded with
    another model are never returned.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    namespace_id: uuid.UUID
    collection_ids: tuple[uuid.UUID, ...] = Field(min_length=1)
    embedding_model: str = Field(min_length=1)
    path_prefix: tuple[str, ...] = ()

    @field_validator("collection_ids")
    @classmethod
    def _dedupe_keeping_order(cls, ids: tuple[uuid.UUID, ...]) -> tuple[uuid.UUID, ...]:
        return tuple(dict.fromkeys(ids))

    @field_validator("embedding_model")
    @classmethod
    def _not_blank(cls, model: str) -> str:
        if not model.strip():
            raise ValueError("embedding_model must not be blank")
        return model

    @field_validator("path_prefix")
    @classmethod
    def _no_blank_keys(cls, keys: tuple[str, ...]) -> tuple[str, ...]:
        if any(not key for key in keys):
            raise ValueError("path_prefix keys must not be empty")
        return keys


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    chunk_id: uuid.UUID
    collection_id: uuid.UUID
    document_id: uuid.UUID
    document_key: str
    ordinal: int
    text: str
    token_count: int
    heading_trail: tuple[str, ...]
    path_keys: tuple[str, ...]  # keys of the document's hierarchy path, top level first
    page_start: int | None
    page_end: int | None


@dataclass(frozen=True, slots=True)
class RetrievalMetadata:
    strategy: StrategyName
    chunk_count: int
    token_count: int
    # Top-level path groups ``coverage`` could not represent (spec A13), in path order.
    uncovered_group_keys: tuple[str, ...] = ()
    # Requested topic IDs ``targeted`` dropped: unknown, outside the allow-list, or orphaned (A12).
    dropped_topic_ids: tuple[uuid.UUID, ...] = ()


@dataclass(frozen=True, slots=True)
class RetrievedContext:
    chunks: tuple[RetrievedChunk, ...]
    metadata: RetrievalMetadata


@dataclass(frozen=True, slots=True)
class ServedChunk:
    """A chunk read by ID with the canonical topic IDs linked to it (D35).

    ``topic_ids`` come from the database, never from model output: live topics in the
    allow-list linked to this chunk, heaviest link first. Links always point at canonical
    topics (a merge moves them), so alias IDs never appear here.
    """

    chunk: RetrievedChunk
    topic_ids: tuple[uuid.UUID, ...]


@dataclass(frozen=True, slots=True)
class ChunksByIds:
    """The result of reading chunks by ID (spec §6.8).

    ``chunks`` follow the requested order, each ID once. ``missing`` lists, in requested
    order, every requested ID the scope does not serve: unknown, in another namespace, outside
    the allow-list, stale (not the document's served version), or embedded with another model.
    These cases are deliberately indistinguishable, so IDs cannot be probed.
    """

    chunks: tuple[ServedChunk, ...]
    missing: tuple[uuid.UUID, ...]


@dataclass(frozen=True, slots=True)
class UsableTopics:
    """Which requested topics ``targeted`` can use (B31).

    ``canonical`` are the canonical IDs it would search (first-seen order, once each);
    ``dropped`` are the requested IDs it would drop and report: unknown, outside the allow-list
    or another namespace (indistinguishable), and orphaned.
    """

    canonical: tuple[uuid.UUID, ...]
    dropped: tuple[uuid.UUID, ...]
