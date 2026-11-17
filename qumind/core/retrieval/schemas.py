"""Retrieval inputs and outputs (spec §6.6)."""

import uuid
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

__all__ = ["RetrievalMetadata", "RetrievalScope", "RetrievedChunk", "RetrievedContext"]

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
