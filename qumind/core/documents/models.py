"""Collection, document, file, and storage-deletion outbox rows (spec §6.3; migration 0004).

Every table is namespaced (``namespace_id NOT NULL``, RLS enforced in the database). The
``namespace_id`` FK is ``ON DELETE RESTRICT`` (purge deletes rows explicitly first). Parent
links are composite ``(namespace_id, id)`` FKs so a child can never point into another
namespace, and cascade so deleting a collection or document removes its children.
``document_file`` holds every content version, inline or uploaded (D25): ``origin`` says how
it arrived and ``superseded_at IS NULL`` marks the single current source per document (D26,
enforced by a partial unique index). Relationships, when added, must use ``lazy="raise"``.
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

from qumind.core.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class DocumentStatus(StrEnum):
    PENDING = "pending"
    INDEXED = "indexed"
    FAILED = "failed"


class DocumentFileStatus(StrEnum):
    PENDING = "pending"
    STORED = "stored"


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
        CheckConstraint("external_key <> ''", name="external_key_non_empty"),
        CheckConstraint("status IN ('pending', 'indexed', 'failed')", name="status_valid"),
        CheckConstraint("jsonb_typeof(path) = 'array'", name="path_is_array"),
        Index("ix_document_namespace_id_collection_id", "namespace_id", "collection_id"),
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
        CheckConstraint("status IN ('pending', 'stored')", name="status_valid"),
        CheckConstraint("size_bytes >= 0", name="size_bytes_non_negative"),
        CheckConstraint("storage_key <> ''", name="storage_key_non_empty"),
        CheckConstraint("mime_type <> ''", name="mime_type_non_empty"),
        CheckConstraint("content_hash <> ''", name="content_hash_non_empty"),
        Index("ix_document_file_namespace_id_document_id", "namespace_id", "document_id"),
        Index(
            "uq_document_file_namespace_id_document_id_current",
            "namespace_id",
            "document_id",
            unique=True,
            postgresql_where=text("superseded_at IS NULL"),
        ),
    )

    namespace_id: Mapped[uuid.UUID] = _namespace_fk()
    document_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    origin: Mapped[str] = mapped_column(Text, nullable=False)
    storage_key: Mapped[str] = mapped_column(Text, nullable=False)
    mime_type: Mapped[str] = mapped_column(Text, nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    content_hash: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text(f"'{DocumentFileStatus.PENDING.value}'")
    )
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
