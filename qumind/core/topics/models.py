"""Topic, alias, and topic-chunk rows (spec §6.3, §6.5; migration 0007).

Every table is namespaced (``namespace_id NOT NULL``, RLS enforced in the database). The
``namespace_id`` FK is ``ON DELETE RESTRICT`` (purge deletes rows explicitly first). Parent
links are composite ``(namespace_id, id)`` FKs so a row can never point into another
namespace, and cascade so deleting a collection, topic, or chunk removes what hangs off it.
Relationships, when added, must use ``lazy="raise"``.
"""

import uuid

from sqlalchemy import (
    CheckConstraint,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from qumind.core.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin
from qumind.core.documents.models import EMBEDDING_DIMENSIONS, Vector


def _namespace_fk() -> Mapped[uuid.UUID]:
    return mapped_column(
        UUID(as_uuid=True), ForeignKey("namespace.id", ondelete="RESTRICT"), nullable=False
    )


class Topic(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """A canonical concept within one collection, embedded for merge and targeted retrieval.

    ``document_count`` is the number of documents currently linking the topic; listings hide
    topics at 0 (A12). Merged-away topics are deleted and survive only as ``TopicAlias`` rows.
    """

    __tablename__ = "topic"
    __table_args__ = (
        ForeignKeyConstraint(
            ["namespace_id", "collection_id"],
            ["collection.namespace_id", "collection.id"],
            ondelete="CASCADE",
        ),
        UniqueConstraint("namespace_id", "id", name="uq_topic_namespace_id_id"),
        CheckConstraint("label <> ''", name="label_non_empty"),
        CheckConstraint("embedding_model <> ''", name="embedding_model_non_empty"),
        CheckConstraint("document_count >= 0", name="document_count_non_negative"),
        Index("ix_topic_namespace_id_collection_id", "namespace_id", "collection_id"),
        Index(
            "ix_topic_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    namespace_id: Mapped[uuid.UUID] = _namespace_fk()
    collection_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    label: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIMENSIONS), nullable=False)
    embedding_model: Mapped[str] = mapped_column(Text, nullable=False)
    document_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))


class TopicAlias(TimestampMixin, Base):
    """Maps a merged-away topic ID to its canonical topic.

    ``old_topic_id`` has no FK: the old ``topic`` row is gone, and this row keeps the ID
    resolvable. Chains are collapsed by the merge service, so resolution is one lookup.
    """

    __tablename__ = "topic_alias"
    __table_args__ = (
        ForeignKeyConstraint(
            ["namespace_id", "canonical_topic_id"],
            ["topic.namespace_id", "topic.id"],
            ondelete="CASCADE",
        ),
        CheckConstraint("old_topic_id <> canonical_topic_id", name="not_self"),
        Index(
            "ix_topic_alias_namespace_id_canonical_topic_id", "namespace_id", "canonical_topic_id"
        ),
    )

    old_topic_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    namespace_id: Mapped[uuid.UUID] = _namespace_fk()
    canonical_topic_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)


class TopicChunk(TimestampMixin, Base):
    """Links a topic to a chunk that covers it; ``weight`` ranks chunks within a topic."""

    __tablename__ = "topic_chunk"
    __table_args__ = (
        ForeignKeyConstraint(
            ["namespace_id", "topic_id"],
            ["topic.namespace_id", "topic.id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["namespace_id", "chunk_id"],
            ["chunk.namespace_id", "chunk.id"],
            ondelete="CASCADE",
        ),
        CheckConstraint("weight >= 0", name="weight_non_negative"),
        Index("ix_topic_chunk_namespace_id_chunk_id", "namespace_id", "chunk_id"),
    )

    topic_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    chunk_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    namespace_id: Mapped[uuid.UUID] = _namespace_fk()
    weight: Mapped[float] = mapped_column(Float, nullable=False)
