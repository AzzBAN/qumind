"""``job`` and ``webhook_delivery`` rows (spec §6.3, §6.7, D17; migration 0008).

Both tables are namespaced (``namespace_id NOT NULL``, RLS enforced in the database, FK
``ON DELETE RESTRICT`` per the purge convention). ``job.client_app_id`` (composite FK to the
namespace's client app) scopes idempotency:
``UNIQUE (client_app_id, idempotency_key)`` (A6). ``cancelled`` is internal and set only by
purge (D17). ``webhook_delivery`` links to its job through a composite FK so it can never
cross namespaces. Relationships, when added, must use ``lazy="raise"``.
"""

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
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


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class WebhookDeliveryStatus(StrEnum):
    PENDING = "pending"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


def _namespace_fk() -> Mapped[uuid.UUID]:
    return mapped_column(
        UUID(as_uuid=True), ForeignKey("namespace.id", ondelete="RESTRICT"), nullable=False
    )


class Job(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "job"
    __table_args__ = (
        UniqueConstraint(
            "client_app_id", "idempotency_key", name="uq_job_client_app_id_idempotency_key"
        ),
        UniqueConstraint("namespace_id", "id", name="uq_job_namespace_id_id"),
        ForeignKeyConstraint(
            ["client_app_id", "namespace_id"],
            ["namespace.client_app_id", "namespace.id"],
            ondelete="RESTRICT",
        ),
        CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')",
            name="status_valid",
        ),
        CheckConstraint("pipeline <> ''", name="pipeline_non_empty"),
        CheckConstraint("idempotency_key <> ''", name="idempotency_key_non_empty"),
        CheckConstraint("request_fingerprint <> ''", name="request_fingerprint_non_empty"),
        CheckConstraint("attempts >= 0", name="attempts_non_negative"),
        Index("ix_job_namespace_id_status", "namespace_id", "status"),
        Index(
            "ix_job_updated_at_queued",
            "updated_at",
            postgresql_where=text("status = 'queued'"),
        ),
        Index(
            "ix_job_started_at_running",
            "started_at",
            postgresql_where=text("status = 'running'"),
        ),
    )

    namespace_id: Mapped[uuid.UUID] = _namespace_fk()
    client_app_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    pipeline: Mapped[str] = mapped_column(Text, nullable=False)
    idempotency_key: Mapped[str] = mapped_column(Text, nullable=False)
    # Hash of the submitted request: a true retry vs a conflicting key reuse (A6).
    request_fingerprint: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text(f"'{JobStatus.QUEUED.value}'")
    )
    input: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    output: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    error: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class WebhookDelivery(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "webhook_delivery"
    __table_args__ = (
        ForeignKeyConstraint(
            ["namespace_id", "job_id"], ["job.namespace_id", "job.id"], ondelete="CASCADE"
        ),
        CheckConstraint("status IN ('pending', 'succeeded', 'failed')", name="status_valid"),
        CheckConstraint("attempt >= 0", name="attempt_non_negative"),
        CheckConstraint(
            "response_code IS NULL OR response_code BETWEEN 100 AND 599",
            name="response_code_http",
        ),
        Index("ix_webhook_delivery_namespace_id_job_id", "namespace_id", "job_id"),
        Index(
            "ix_webhook_delivery_next_attempt_at_pending",
            "next_attempt_at",
            postgresql_where=text("status = 'pending'"),
        ),
    )

    namespace_id: Mapped[uuid.UUID] = _namespace_fk()
    job_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text(f"'{WebhookDeliveryStatus.PENDING.value}'")
    )
    response_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    next_attempt_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
