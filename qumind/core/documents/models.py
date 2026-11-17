"""Collection, document, file, and storage-deletion outbox rows (spec §6.3; migrations 0004, 0006).

Every table is namespaced (``namespace_id NOT NULL``, RLS enforced in the database). The
``namespace_id`` FK is ``ON DELETE RESTRICT`` (purge deletes rows explicitly first). Parent
links are composite ``(namespace_id, id)`` FKs so a child can never point into another
namespace, and cascade so deleting a collection or document removes its children.
``document_file`` holds every content version, inline, uploaded, or fetched (D25, D29):
``origin`` says how it arrived and ``superseded_at IS NULL`` marks the single current source
per document (D26, enforced by a partial unique index). Relationships, when added, must use
``lazy="raise"``.
"""

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import UserDefinedType

from qumind.core.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class DocumentStatus(StrEnum):
    PENDING = "pending"
    INDEXED = "indexed"
    FAILED = "failed"


class DocumentFileStatus(StrEnum):
    PENDING = "pending"
    STORED = "stored"
    FAILED = "failed"


class DocumentFileOrigin(StrEnum):
    INLINE = "inline"
    UPLOAD = "upload"
    FETCH = "fetch"


def _namespace_fk() -> Mapped[uuid.UUID]:
    return mapped_column(
        UUID(as_uuid=True), ForeignKey("namespace.id", ondelete="RESTRICT"), nullable=False
    )


class Collection(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "collection"
    __table_args__ = (
        UniqueConstraint(
            "namespace_id", "external_key", name="uq_collection_namespace_id_external_key"
        ),
        UniqueConstraint("namespace_id", "id", name="uq_collection_namespace_id_id"),
        CheckConstraint("external_key <> ''", name="external_key_non_empty"),
    )

    namespace_id: Mapped[uuid.UUID] = _namespace_fk()
    external_key: Mapped[str] = mapped_column(Text, nullable=False)
    title: Mapped[str | None] = mapped_column(Text, nullable=True)
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )


class Document(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """A unit of content in one collection.

    ``collection_id`` is immutable: documents never move between collections (no code path
    updates it), which is what keeps the denormalized ``chunk.collection_id`` correct.
    """

    __tablename__ = "document"
    __table_args__ = (
        ForeignKeyConstraint(
            ["namespace_id", "collection_id"],
            ["collection.namespace_id", "collection.id"],
            ondelete="CASCADE",
        ),
        UniqueConstraint(
            "namespace_id",
            "collection_id",
            "external_key",
            name="uq_document_namespace_id_collection_id_external_key",
        ),
        UniqueConstraint("namespace_id", "id", name="uq_document_namespace_id_id"),
        # FK target for chunk, so chunk.collection_id always equals its document's collection.
        UniqueConstraint(
            "namespace_id", "collection_id", "id", name="uq_document_namespace_id_collection_id_id"
        ),
        CheckConstraint("external_key <> ''", name="external_key_non_empty"),
        CheckConstraint("status IN ('pending', 'indexed', 'failed')", name="status_valid"),
        CheckConstraint("jsonb_typeof(path) = 'array'", name="path_is_array"),
        Index("ix_document_namespace_id_collection_id", "namespace_id", "collection_id"),
        # Migration 0008: stale-pending sweeper scan.
        Index(
            "ix_document_updated_at_pending",
            "updated_at",
            postgresql_where=text("status = 'pending'"),
        ),
    )

    namespace_id: Mapped[uuid.UUID] = _namespace_fk()
    collection_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    external_key: Mapped[str] = mapped_column(Text, nullable=False)
    path: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    title: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Latest content received; NULL until content arrives (spec §6.4 rule 5).
    content_hash: Mapped[str | None] = mapped_column(Text, nullable=True)
    # The version retrieval serves; NULL until first indexed.
    indexed_content_hash: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_updated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text(f"'{DocumentStatus.PENDING.value}'")
    )
    index_error: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )


class DocumentFile(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """A content source version. Superseded rows are kept until delete or purge (D21, D26)."""

    __tablename__ = "document_file"
    __table_args__ = (
        ForeignKeyConstraint(
            ["namespace_id", "document_id"],
            ["document.namespace_id", "document.id"],
            ondelete="CASCADE",
        ),
        UniqueConstraint(
            "namespace_id", "storage_key", name="uq_document_file_namespace_id_storage_key"
        ),
        CheckConstraint("origin IN ('inline', 'upload', 'fetch')", name="origin_valid"),
        CheckConstraint("status IN ('pending', 'stored', 'failed')", name="status_valid"),
        CheckConstraint("size_bytes >= 0", name="size_bytes_non_negative"),
        CheckConstraint("storage_key <> ''", name="storage_key_non_empty"),
        CheckConstraint("mime_type <> ''", name="mime_type_non_empty"),
        CheckConstraint("content_hash <> ''", name="content_hash_non_empty"),
        # D29 (migration 0006): fetch rows carry a URL; only fetch rows may be pending/failed;
        # a row is stored exactly when its content (hash, size, media type) is known.
        CheckConstraint(
            "(origin = 'fetch') = (source_url IS NOT NULL)", name="fetch_has_source_url"
        ),
        CheckConstraint("origin = 'fetch' OR status = 'stored'", name="non_fetch_is_stored"),
        CheckConstraint(
            "CASE WHEN status = 'stored' "
            "THEN content_hash IS NOT NULL AND size_bytes IS NOT NULL AND mime_type IS NOT NULL "
            "ELSE content_hash IS NULL AND size_bytes IS NULL AND mime_type IS NULL END",
            name="stored_iff_content_known",
        ),
        CheckConstraint(
            "source_url IS NULL "
            "OR (source_url LIKE 'https://%' AND char_length(source_url) <= 2048)",
            name="source_url_https_bounded",
        ),
        Index("ix_document_file_namespace_id_document_id", "namespace_id", "document_id"),
        Index(
            "uq_document_file_namespace_id_document_id_current",
            "namespace_id",
            "document_id",
            unique=True,
            postgresql_where=text("superseded_at IS NULL"),
        ),
        # C3 (migration 0008): stale-fetch sweeper scan.
        Index(
            "ix_document_file_stale_fetch",
            "namespace_id",
            "updated_at",
            postgresql_where=text(
                "status = 'pending' AND superseded_at IS NULL AND origin = 'fetch'"
            ),
        ),
    )

    namespace_id: Mapped[uuid.UUID] = _namespace_fk()
    document_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    origin: Mapped[str] = mapped_column(Text, nullable=False)
    storage_key: Mapped[str] = mapped_column(Text, nullable=False)
    # HTTPS URL of a fetch source (D29); never returned to clients.
    source_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    # mime_type, size_bytes, and content_hash are set exactly when status is "stored".
    mime_type: Mapped[str | None] = mapped_column(Text, nullable=True)
    size_bytes: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    content_hash: Mapped[str | None] = mapped_column(Text, nullable=True)
    # No server default: every insert states the status.
    status: Mapped[str] = mapped_column(Text, nullable=False)
    # NULL = the current source (D26).
    superseded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class StorageDeletion(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Outbox row: delete every stored file under ``storage_prefix`` (D18)."""

    __tablename__ = "storage_deletion"
    __table_args__ = (
        CheckConstraint("attempts >= 0", name="attempts_non_negative"),
        CheckConstraint("storage_prefix <> ''", name="storage_prefix_non_empty"),
        Index("ix_storage_deletion_namespace_id", "namespace_id"),
        Index("ix_storage_deletion_next_attempt_at", "next_attempt_at"),
    )

    namespace_id: Mapped[uuid.UUID] = _namespace_fk()
    storage_prefix: Mapped[str] = mapped_column(Text, nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    next_attempt_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)


EMBEDDING_DIMENSIONS = 1024  # B3 / O1: Qwen3-Embedding-0.6B; changing it needs a migration.


class Vector(UserDefinedType[Any]):
    """pgvector ``vector(N)`` column type (DDL only; bind/result handling is the repo's job)."""

    cache_ok = True

    def __init__(self, dimensions: int) -> None:
        self.dimensions = dimensions

    def get_col_spec(self, **kw: Any) -> str:  # noqa: ANN401  # signature fixed by SQLAlchemy
        return f"vector({self.dimensions})"


class Chunk(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """An embedded text piece of one document version (spec §6.3, migration 0005).

    ``content_hash`` is the source version the chunk came from (B17): old and new sets for a
    document coexist, and retrieval serves only chunks whose ``content_hash`` equals
    ``document.indexed_content_hash``. ``collection_id`` is denormalized from the document (a
    composite FK enforces equality) so vector search filters namespace and collection here.
    """

    __tablename__ = "chunk"
    __table_args__ = (
        ForeignKeyConstraint(
            ["namespace_id", "collection_id", "document_id"],
            ["document.namespace_id", "document.collection_id", "document.id"],
            ondelete="CASCADE",
        ),
        UniqueConstraint(
            "namespace_id",
            "document_id",
            "content_hash",
            "ordinal",
            name="uq_chunk_namespace_id_document_id_content_hash_ordinal",
        ),
        UniqueConstraint("namespace_id", "id", name="uq_chunk_namespace_id_id"),
        CheckConstraint("content_hash <> ''", name="content_hash_non_empty"),
        CheckConstraint("embedding_model <> ''", name="embedding_model_non_empty"),
        CheckConstraint("ordinal >= 0", name="ordinal_non_negative"),
        CheckConstraint("token_count >= 0", name="token_count_non_negative"),
        CheckConstraint("jsonb_typeof(heading_trail) = 'array'", name="heading_trail_is_array"),
        CheckConstraint("jsonb_typeof(document_path) = 'array'", name="document_path_is_array"),
        CheckConstraint(
            "(page_start IS NULL) = (page_end IS NULL) "
            "AND (page_start IS NULL OR (page_start >= 1 AND page_end >= page_start))",
            name="page_range_valid",
        ),
        Index("ix_chunk_namespace_id_collection_id", "namespace_id", "collection_id"),
        Index(
            "ix_chunk_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    namespace_id: Mapped[uuid.UUID] = _namespace_fk()
    collection_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    document_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    content_hash: Mapped[str] = mapped_column(Text, nullable=False)
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    heading_trail: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    document_path: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    page_start: Mapped[int | None] = mapped_column(Integer, nullable=True)
    page_end: Mapped[int | None] = mapped_column(Integer, nullable=True)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIMENSIONS), nullable=False)
    embedding_model: Mapped[str] = mapped_column(Text, nullable=False)
    # Declared last: the attribute name shadows sqlalchemy.text() inside this class body.
    text: Mapped[str] = mapped_column(Text, nullable=False)
