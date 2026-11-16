"""Collection and document inputs, read models, and upsert outcomes (spec §6.4)."""

import uuid
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue, model_validator

from qumind.core.documents.models import Collection, Document, StorageDeletion
from qumind.core.documents.models import DocumentStatus as DocumentStatus  # re-export for adapters

type ContentType = Literal["text/markdown", "text/plain"]
DEFAULT_CONTENT_TYPE: ContentType = "text/markdown"


def _reject_explicit_null(model: BaseModel, fields: tuple[str, ...]) -> None:
    """D27: an explicit ``null`` for these fields is a value error (422), not 'omitted'."""
    for name in fields:
        if name in model.model_fields_set and getattr(model, name) is None:
            msg = f"{name} must not be null; omit it to leave it unchanged"
            raise ValueError(msg)


class DocumentOutcome(StrEnum):
    """Extensible in ``/v1``: clients must tolerate unknown values (D16)."""

    CREATED = "created"
    CONTENT_CHANGED = "content_changed"
    REINDEX_QUEUED = "reindex_queued"
    METADATA_CHANGED = "metadata_changed"
    UNCHANGED = "unchanged"
    STALE_IGNORED = "stale_ignored"
    FETCH_QUEUED = "fetch_queued"


class PathSegment(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str = Field(min_length=1, description="Stable key of this level", examples=["unit-1"])
    title: str | None = Field(default=None, description="Display title", examples=["Unit 1"])
    sort_order: int = Field(default=0, ge=0, description="Order among siblings", examples=[0])


class CollectionUpsert(BaseModel):
    """Omitted fields leave the stored value unchanged; an explicit ``title: null`` clears it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    title: str | None = Field(default=None, description="Display title", examples=["Handbook"])
    metadata: dict[str, JsonValue] | None = Field(default=None, description="Free-form metadata")

    @model_validator(mode="after")
    def _no_null_metadata(self) -> "CollectionUpsert":
        _reject_explicit_null(self, ("metadata",))
        return self

    @property
    def clears_title(self) -> bool:
        return "title" in self.model_fields_set and self.title is None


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
    """Omitted fields are left as they are (spec §6.4 rule 5, D27).

    An explicit ``title: null`` clears the title; explicit ``null`` for ``content``, ``path`` or
    ``metadata`` is rejected.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Inline markdown or text. Omit to keep the current content; `null` is rejected (422)"
        ),
        examples=["# Title"],
    )
    path: list[PathSegment] | None = Field(
        default=None,
        description=(
            "Ordered path hierarchy. Omit to keep it; `null` is rejected (422), send `[]` to clear"
        ),
    )
    title: str | None = Field(
        default=None,
        description="Display title. Omit to keep it; `null` clears it",
        examples=["Intro"],
    )
    metadata: dict[str, JsonValue] | None = Field(default=None, description="Free-form metadata")
    source_updated_at: AwareDatetime | None = Field(
        default=None, description="Source modification time; older than stored is ignored"
    )
    content_type: ContentType = Field(
        default=DEFAULT_CONTENT_TYPE,
        description=(
            "Optional parser for inline content: `text/markdown` (default) or `text/plain`. "
            "Not part of the content hash, so changing only this does not re-index"
        ),
        examples=["text/markdown"],
    )

    @model_validator(mode="after")
    def _no_null_content_path_metadata(self) -> "DocumentUpsert":
        _reject_explicit_null(self, ("content", "path", "metadata"))
        return self

    @property
    def clears_title(self) -> bool:
        return "title" in self.model_fields_set and self.title is None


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


@dataclass(frozen=True, slots=True)
class IndexFollowUp:
    """The caller enqueues the indexing task for this content version after commit."""

    content_hash: str


@dataclass(frozen=True, slots=True)
class FetchFollowUp:
    """The caller enqueues the fetch task for this ``document_file`` row after commit (D29)."""

    file_id: uuid.UUID


class DocumentUpsertResult(BaseModel):
    """What the route maps to ``{document_key, status, outcome}``; the rest is for the caller."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_id: uuid.UUID
    collection_id: uuid.UUID
    document_key: str
    status: DocumentStatus
    outcome: DocumentOutcome
    follow_up: IndexFollowUp | FetchFollowUp | None = Field(
        default=None, description="Task the caller enqueues after commit, if any"
    )
    content_hash: str | None = Field(description="The document's current content hash")


@dataclass(frozen=True, slots=True)
class DocumentChanges:
    """Column changes for an existing document. ``None`` means leave the column alone."""

    path: list[dict[str, Any]] | None = None
    title: str | None = None
    clear_title: bool = False  # title -> NULL (``title=None`` alone means leave alone)
    metadata: dict[str, Any] | None = None
    source_updated_at: datetime | None = None
    content_hash: str | None = None
    clear_content_hash: bool = False  # content_hash -> NULL (a fetch is pending, D29)
    reset_for_indexing: bool = False  # status -> pending, index_error -> NULL

    @property
    def is_empty(self) -> bool:
        return (
            self.path is None
            and self.title is None
            and not self.clear_title
            and self.metadata is None
            and self.source_updated_at is None
            and self.content_hash is None
            and not self.clear_content_hash
            and not self.reset_for_indexing
        )


@dataclass(frozen=True, slots=True)
class NewChunk:
    """One embedded chunk to store for a document version (B17). ``embedding`` must have
    the ``chunk.embedding`` column's dimension; pages are both set or both ``None``.
    """

    ordinal: int
    text: str
    token_count: int
    heading_trail: tuple[str, ...]
    document_path: tuple[str, ...]
    page_start: int | None
    page_end: int | None
    embedding: tuple[float, ...]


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
