"""``usage_event`` ledger row (spec §6.3, D20, D22, D36; see migrations 0003, 0008, 0010).

One row per model call. ``document_id`` deliberately has no foreign key, so the ledger
survives document deletes; ``job_id`` has a composite ``(namespace_id, job_id)`` FK to
``job`` (migration 0008, ``ON DELETE RESTRICT``); ``request_id`` correlates synchronous
model calls (migration 0010, no FK). Cost is an integer (``cost_micros``), never a float
or numeric.

``namespace_id`` is ON DELETE RESTRICT: purge (spec §6.13) deletes usage rows explicitly
first (privileged role, ``app.namespace_id`` set, since FORCE RLS applies to the owner too);
the final namespace delete is an invariant check.
"""

import uuid
from datetime import datetime
from enum import StrEnum

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    Text,
    TypeDecorator,
    func,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.engine import Dialect
from sqlalchemy.orm import Mapped, mapped_column

from qumind.core.db.base import Base, UUIDPrimaryKeyMixin
from qumind.core.usage_types import AttemptOutcome


class UsageSource(StrEnum):
    JOB = "job"
    INDEXING = "indexing"
    REQUEST = "request"


class _UsageSourceType(TypeDecorator[UsageSource]):
    """``text`` column holding a :class:`UsageSource` value (the CHECK enforces the set)."""

    impl = Text
    cache_ok = True

    def process_bind_param(self, value: UsageSource | None, dialect: Dialect) -> str | None:
        return None if value is None else UsageSource(value).value

    def process_result_value(self, value: str | None, dialect: Dialect) -> UsageSource | None:
        return None if value is None else UsageSource(value)


class _AttemptOutcomeType(TypeDecorator[AttemptOutcome]):
    """``text`` column holding an :class:`AttemptOutcome` value (the CHECK enforces the set)."""

    impl = Text
    cache_ok = True

    def process_bind_param(self, value: AttemptOutcome | None, dialect: Dialect) -> str | None:
        return None if value is None else AttemptOutcome(value).value

    def process_result_value(self, value: str | None, dialect: Dialect) -> AttemptOutcome | None:
        return None if value is None else AttemptOutcome(value)


_OUTCOME_VALUES = ", ".join(f"'{o.value}'" for o in AttemptOutcome)


class UsageEvent(UUIDPrimaryKeyMixin, Base):
    __tablename__ = "usage_event"
    __table_args__ = (
        CheckConstraint("source IN ('job', 'indexing', 'request')", name="source_valid"),
        CheckConstraint(
            "(source = 'job' AND job_id IS NOT NULL AND job_attempt IS NOT NULL"
            " AND document_id IS NULL AND document_key IS NULL AND collection_key IS NULL"
            " AND request_id IS NULL)"
            " OR (source = 'indexing' AND document_id IS NOT NULL AND document_key IS NOT NULL"
            " AND collection_key IS NOT NULL AND job_id IS NULL AND job_attempt IS NULL"
            " AND request_id IS NULL)"
            " OR (source = 'request' AND request_id IS NOT NULL"
            " AND job_id IS NULL AND job_attempt IS NULL"
            " AND document_id IS NULL AND document_key IS NULL AND collection_key IS NULL)",
            name="source_columns_match",
        ),
        CheckConstraint(
            "input_tokens >= 0 AND output_tokens >= 0 AND duration_ms >= 0 AND cost_micros >= 0",
            name="amounts_non_negative",
        ),
        CheckConstraint("job_attempt IS NULL OR job_attempt >= 1", name="job_attempt_positive"),
        CheckConstraint(f"outcome IN ({_OUTCOME_VALUES})", name="outcome_valid"),
        CheckConstraint(
            "estimated_input_tokens IS NULL OR estimated_input_tokens >= 0",
            name="estimated_input_tokens_non_negative",
        ),
        CheckConstraint(
            "estimated_input_tokens IS NULL OR has_server_usage = false",
            name="estimate_only_without_server_usage",
        ),
        CheckConstraint("currency ~ '^[A-Z]{3}$'", name="currency_iso"),
        CheckConstraint("model <> ''", name="model_non_empty"),
        CheckConstraint("role <> ''", name="role_non_empty"),
        CheckConstraint(
            "document_key IS NULL OR document_key <> ''", name="document_key_non_empty"
        ),
        CheckConstraint(
            "collection_key IS NULL OR collection_key <> ''", name="collection_key_non_empty"
        ),
        ForeignKeyConstraint(
            ["namespace_id", "job_id"], ["job.namespace_id", "job.id"], ondelete="RESTRICT"
        ),
        Index("ix_usage_event_namespace_id_job_id", "namespace_id", "job_id"),
        Index("ix_usage_event_namespace_id_document_id", "namespace_id", "document_id"),
        Index("ix_usage_event_namespace_id_request_id", "namespace_id", "request_id"),
    )

    namespace_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("namespace.id", ondelete="RESTRICT"), nullable=False
    )
    source: Mapped[UsageSource] = mapped_column(
        _UsageSourceType(),
        nullable=False,
    )
    # Composite FK (namespace_id, job_id) -> job (migration 0008, D20).
    job_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    job_attempt: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # No FK: ledger semantics (D20). Keys are snapshots (D22).
    document_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    document_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    collection_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Per-call correlation id for synchronous model calls (migration 0010, D36).
    request_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    role: Mapped[str] = mapped_column(Text, nullable=False)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    duration_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    cost_micros: Mapped[int] = mapped_column(BigInteger, nullable=False)
    currency: Mapped[str] = mapped_column(Text, nullable=False)
    # One row per attempt (D12/O6). Estimates stay separate from measured input_tokens.
    outcome: Mapped[AttemptOutcome] = mapped_column(_AttemptOutcomeType(), nullable=False)
    has_server_usage: Mapped[bool] = mapped_column(Boolean, nullable=False)
    estimated_input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Append-only ledger: created_at only, no updated_at.
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
