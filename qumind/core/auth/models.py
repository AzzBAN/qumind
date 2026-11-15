"""Control-plane rows: ``client_app`` and ``api_key``.

No ``namespace_id`` and no RLS (API-key resolution happens before a namespace is known). The
runtime role has SELECT only; the admin CLI writes these through the owner role.
"""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Index, LargeBinary, Text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from qumind.core.db.base import Base, UUIDPrimaryKeyMixin
from qumind.core.db.base import TimestampMixin as _Timestamps


class _CreatedAtMixin:
    """Spec §6.3 gives these control-plane rows ``created_at`` only."""

    created_at = _Timestamps.created_at


class ClientApp(UUIDPrimaryKeyMixin, _CreatedAtMixin, Base):
    __tablename__ = "client_app"

    name: Mapped[str] = mapped_column(Text, nullable=False)
    webhook_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    # AES-GCM envelope (nonce + ciphertext), B14. Recoverable, so encrypted, never hashed.
    webhook_secret: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)


class ApiKey(UUIDPrimaryKeyMixin, _CreatedAtMixin, Base):
    __tablename__ = "api_key"
    __table_args__ = (
        Index("uq_api_key_key_hash", "key_hash", unique=True),
        Index("ix_api_key_client_app_id", "client_app_id"),
    )

    client_app_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("client_app.id", ondelete="CASCADE"), nullable=False
    )
    # HMAC-SHA256(pepper, key), 32 bytes (B13).
    key_hash: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    key_prefix: Mapped[str] = mapped_column(Text, nullable=False)
    label: Mapped[str | None] = mapped_column(Text, nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
