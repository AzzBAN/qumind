"""Namespace data access. Takes a session from the unit of work; never opens transactions.

Every method names the owning ``client_app_id`` and filters by it, in addition to RLS.
"""

import uuid
from datetime import datetime

from sqlalchemy import select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.tenancy.models import Namespace, NamespaceStatus

_FENCE_SQL = text("SELECT status FROM namespace WHERE id = :id FOR SHARE")


class NamespaceRepo:
    async def insert_if_absent(
        self, session: AsyncSession, client_app_id: uuid.UUID, external_key: str
    ) -> None:
        """Insert an active namespace; an existing row (any status) is left untouched."""
        stmt = (
            pg_insert(Namespace)
            .values(client_app_id=client_app_id, external_key=external_key)
            .on_conflict_do_nothing(constraint="uq_namespace_client_app_external")
        )
        await session.execute(stmt)

    async def get_by_external_key(
        self, session: AsyncSession, client_app_id: uuid.UUID, external_key: str
    ) -> Namespace | None:
        stmt = select(Namespace).where(
            Namespace.client_app_id == client_app_id, Namespace.external_key == external_key
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    async def get_by_id(
        self, session: AsyncSession, client_app_id: uuid.UUID, namespace_id: uuid.UUID
    ) -> Namespace | None:
        stmt = select(Namespace).where(
            Namespace.client_app_id == client_app_id, Namespace.id == namespace_id
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    async def set_status(
        self,
        session: AsyncSession,
        client_app_id: uuid.UUID,
        namespace_id: uuid.UUID,
        *,
        status: NamespaceStatus,
        frozen_at: datetime | None,
    ) -> Namespace | None:
        """Update status/frozen_at of a non-purging namespace; ``None`` if no such row."""
        stmt = (
            update(Namespace)
            .where(
                Namespace.client_app_id == client_app_id,
                Namespace.id == namespace_id,
                Namespace.status != NamespaceStatus.PURGING,
            )
            .values(status=status, frozen_at=frozen_at)
            .returning(Namespace)
            .execution_options(synchronize_session=False)
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    async def lock_status_for_share(
        self, session: AsyncSession, namespace_id: uuid.UUID
    ) -> str | None:
        """``SELECT status ... FOR SHARE`` by id (D17); visible under namespace-only context."""
        return (await session.execute(_FENCE_SQL, {"id": namespace_id})).scalar_one_or_none()
