"""Collection and document inputs, read models, and upsert outcomes (spec §6.4)."""

import uuid
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue

from qumind.core.documents.models import Collection, Document, DocumentStatus, StorageDeletion


class DocumentOutcome(StrEnum):
    """Extensible in ``/v1``: clients must tolerate unknown values (D16)."""

    CREATED = "created"
    CONTENT_CHANGED = "content_changed"
    REINDEX_QUEUED = "reindex_queued"
    METADATA_CHANGED = "metadata_changed"
    UNCHANGED = "unchanged"
    STALE_IGNORED = "stale_ignored"


class PathSegment(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str = Field(min_length=1, description="Stable key of this level", examples=["unit-1"])
    title: str | None = Field(default=None, description="Display title", examples=["Unit 1"])
    sort_order: int = Field(default=0, ge=0, description="Order among siblings", examples=[0])


class CollectionUpsert(BaseModel):
    """Omitted (``None``) fields leave the stored value unchanged."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    title: str | None = Field(default=None, description="Display title", examples=["Handbook"])
    metadata: dict[str, JsonValue] | None = Field(default=None, description="Free-form metadata")


class CollectionRead(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: uuid.UUID
    external_key: str
    title: str | None
    metadata: dict[str, Any]
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_row(cls, row: Collection) -> "CollectionRead":
        return cls(
            id=row.id,
            external_key=row.external_key,
            title=row.title,
            metadata=row.metadata_,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )


class DocumentUpsert(BaseModel):
    """``None`` means omitted: that part of the document is left as it is (spec §6.4 rule 5)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    content: str | None = Field(
        default=None, min_length=1, description="Inline markdown or text", examples=["# Title"]
    )
    path: list[PathSegment] | None = Field(default=None, description="Ordered path hierarchy")
    title: str | None = Field(default=None, description="Display title", examples=["Intro"])
    metadata: dict[str, JsonValue] | None = Field(default=None, description="Free-form metadata")
    source_updated_at: AwareDatetime | None = Field(
        default=None, description="Source modification time; older than stored is ignored"
    )


class DocumentRead(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: uuid.UUID
    collection_id: uuid.UUID
    external_key: str
    path: list[dict[str, Any]]
    title: str | None
    content_hash: str | None
    indexed_content_hash: str | None
    source_updated_at: datetime | None
    status: DocumentStatus
    index_error: dict[str, Any] | None
    metadata: dict[str, Any]
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_row(cls, row: Document) -> "DocumentRead":
        return cls(
            id=row.id,
            collection_id=row.collection_id,
            external_key=row.external_key,
            path=row.path,
            title=row.title,
            content_hash=row.content_hash,
            indexed_content_hash=row.indexed_content_hash,
            source_updated_at=row.source_updated_at,
            status=DocumentStatus(row.status),
            index_error=row.index_error,
            metadata=row.metadata_,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )


class DocumentUpsertResult(BaseModel):
    """What the route maps to ``{document_key, status, outcome}``; the rest is for the caller."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_id: uuid.UUID
    collection_id: uuid.UUID
    document_key: str
    status: DocumentStatus
    outcome: DocumentOutcome
    should_index: bool = Field(description="Caller enqueues an indexing task after commit")
    content_hash: str | None = Field(description="Hash to index (the task's expected_hash)")


@dataclass(frozen=True, slots=True)
class DocumentChanges:
    """Column changes for an existing document. ``None`` means leave the column alone."""

    path: list[dict[str, Any]] | None = None
    title: str | None = None
    metadata: dict[str, Any] | None = None
    source_updated_at: datetime | None = None
    content_hash: str | None = None
    reset_for_indexing: bool = False  # status -> pending, index_error -> NULL

    @property
    def is_empty(self) -> bool:
        return (
            self.path is None
            and self.title is None
            and self.metadata is None
            and self.source_updated_at is None
            and self.content_hash is None
            and not self.reset_for_indexing
        )


class StorageDeletionRead(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: uuid.UUID
    namespace_id: uuid.UUID
    storage_prefix: str
    attempts: int
    next_attempt_at: datetime
    last_error: str | None

    @classmethod
    def from_row(cls, row: StorageDeletion) -> "StorageDeletionRead":
        return cls(
            id=row.id,
            namespace_id=row.namespace_id,
            storage_prefix=row.storage_prefix,
            attempts=row.attempts,
            next_attempt_at=row.next_attempt_at,
            last_error=row.last_error,
        )
