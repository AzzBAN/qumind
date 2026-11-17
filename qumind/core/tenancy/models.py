"""Namespace registry row. RLS policy per spec §6.3 / D24 (see migration 0002)."""

import uuid
from datetime import datetime
from enum import StrEnum

from sqlalchemy import CheckConstraint, DateTime, Enum, ForeignKey, String, UniqueConstraint, text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from qumind.core.db.base import Base, UUIDPrimaryKeyMixin
from qumind.core.db.base import TimestampMixin as _Timestamps


class NamespaceStatus(StrEnum):
    ACTIVE = "active"
    FROZEN = "frozen"
    PURGING = "purging"


class Namespace(UUIDPrimaryKeyMixin, Base):
    __tablename__ = "namespace"
    __table_args__ = (
        UniqueConstraint("client_app_id", "external_key", name="uq_namespace_client_app_external"),
        # Migration 0008: target of job's composite (client_app_id, namespace_id) FK.
        UniqueConstraint("client_app_id", "id", name="uq_namespace_client_app_id_id"),
        CheckConstraint("status IN ('active', 'frozen', 'purging')", name="status_valid"),
    )

    client_app_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("client_app.id", ondelete="RESTRICT"), nullable=False
    )
    external_key: Mapped[str] = mapped_column(String(255), nullable=False)
    status: Mapped[NamespaceStatus] = mapped_column(
        Enum(
            NamespaceStatus,
            native_enum=False,
            length=16,
            create_constraint=False,
            values_callable=lambda e: [m.value for m in e],
        ),
        nullable=False,
        server_default=text("'active'"),
    )
    frozen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at = _Timestamps.created_at
