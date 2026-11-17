"""Namespace lifecycle and the D17 write fence."""

import uuid
from datetime import UTC, datetime
from typing import Protocol

from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.tenancy.errors import (
    NamespaceContextMismatch,
    NamespaceFrozen,
    NamespaceNotFound,
    NamespacePurging,
)
from qumind.core.tenancy.models import Namespace, NamespaceStatus
from qumind.core.tenancy.repo import NamespaceRepo
from qumind.core.tenancy.schemas import NamespaceRead

PUT_ATTEMPTS = 2


class NamespaceStore(Protocol):
    async def insert_if_absent(
        self, session: AsyncSession, client_app_id: uuid.UUID, external_key: str
    ) -> None: ...

    async def get_by_external_key(
        self, session: AsyncSession, client_app_id: uuid.UUID, external_key: str
    ) -> Namespace | None: ...

    async def get_by_id(
        self, session: AsyncSession, client_app_id: uuid.UUID, namespace_id: uuid.UUID
    ) -> Namespace | None: ...

    async def set_status(
        self,
        session: AsyncSession,
        client_app_id: uuid.UUID,
        namespace_id: uuid.UUID,
        *,
        status: NamespaceStatus,
        frozen_at: datetime | None,
    ) -> Namespace | None: ...

    async def lock_status_for_share(
        self, session: AsyncSession, namespace_id: uuid.UUID
    ) -> str | None: ...


def assert_belongs_to(namespace: NamespaceRead, client_app_id: uuid.UUID) -> NamespaceRead:
    """Guard against building an RLS context from mismatched ids (D24 OR semantics)."""
    if namespace.client_app_id != client_app_id:
        raise NamespaceContextMismatch
    return namespace


def require_active(namespace: NamespaceRead) -> NamespaceRead:
    """For job submission (O4): frozen rejects, purging looks missing."""
    if namespace.status is NamespaceStatus.PURGING:
        raise NamespaceNotFound
    if namespace.status is NamespaceStatus.FROZEN:
        raise NamespaceFrozen
    return namespace


async def acquire_write_fence(
    session: AsyncSession, namespace_id: uuid.UUID, *, repo: NamespaceStore | None = None
) -> None:
    """D17: must be the FIRST statement of a write transaction.

    Takes a shared row lock so a concurrent purge (which flips status to ``purging``) waits
    for in-flight writers and later writers see ``purging``. Frozen namespaces still accept
    writes (ingestion, accepted jobs).
    """
    status = await (repo or NamespaceRepo()).lock_status_for_share(session, namespace_id)
    if status is None or status == NamespaceStatus.PURGING:
        raise NamespacePurging


class NamespaceService:
    """Runs inside a client-app-context transaction supplied by the caller."""

    def __init__(self, repo: NamespaceStore | None = None) -> None:
        self._repo: NamespaceStore = repo or NamespaceRepo()

    async def ensure_namespace(
        self, session: AsyncSession, client_app_id: uuid.UUID, external_key: str
    ) -> NamespaceRead:
        """Create if absent, otherwise return the existing row unchanged (never un-freezes)."""
        await self._repo.insert_if_absent(session, client_app_id, external_key)
        return await self.get_by_external_key(session, client_app_id, external_key)

    async def put_namespace(
        self, session: AsyncSession, client_app_id: uuid.UUID, external_key: str
    ) -> NamespaceRead:
        """``ensure_namespace`` for the public ``PUT``: a purging key is a 409, not a 404.

        The key stays reserved until the purge finishes, so it cannot be recreated halfway.
        """
        row = None
        for _ in range(PUT_ATTEMPTS):
            await self._repo.insert_if_absent(session, client_app_id, external_key)
            row = await self._repo.get_by_external_key(session, client_app_id, external_key)
            if row is not None:
                break  # else a purge finished between insert and select: insert again, once
        if row is not None and row.status is NamespaceStatus.PURGING:
            raise NamespacePurging
        return self._visible(row, client_app_id)

    async def get_by_external_key(
        self, session: AsyncSession, client_app_id: uuid.UUID, external_key: str
    ) -> NamespaceRead:
        row = await self._repo.get_by_external_key(session, client_app_id, external_key)
        return self._visible(row, client_app_id)

    async def freeze(
        self, session: AsyncSession, client_app_id: uuid.UUID, external_key: str
    ) -> NamespaceRead:
        current = await self.get_by_external_key(session, client_app_id, external_key)
        if current.status is NamespaceStatus.FROZEN:
            return current
        return await self._transition(session, current, NamespaceStatus.FROZEN, datetime.now(UTC))

    async def unfreeze(
        self, session: AsyncSession, client_app_id: uuid.UUID, external_key: str
    ) -> NamespaceRead:
        current = await self.get_by_external_key(session, client_app_id, external_key)
        if current.status is NamespaceStatus.ACTIVE:
            return current
        return await self._transition(session, current, NamespaceStatus.ACTIVE, None)

    async def begin_purge(
        self, session: AsyncSession, client_app_id: uuid.UUID, external_key: str
    ) -> NamespaceRead:
        """``active|frozen`` to ``purging`` (spec §6.13 step 1); the row is returned as it is now.

        A missing key, another client app's key, and an already purging namespace all raise
        ``NamespaceNotFound``. The update's ``status <> 'purging'`` guard settles a race between
        two deletes, and its row lock waits for in-flight ``FOR SHARE`` writers (D17).
        """
        current = await self.get_by_external_key(session, client_app_id, external_key)
        row = await self._repo.set_status(
            session,
            client_app_id,
            current.id,
            status=NamespaceStatus.PURGING,
            frozen_at=current.frozen_at,
        )
        if row is None:
            raise NamespaceNotFound
        return assert_belongs_to(NamespaceRead.model_validate(row), client_app_id)

    async def _transition(
        self,
        session: AsyncSession,
        current: NamespaceRead,
        status: NamespaceStatus,
        frozen_at: datetime | None,
    ) -> NamespaceRead:
        row = await self._repo.set_status(
            session, current.client_app_id, current.id, status=status, frozen_at=frozen_at
        )
        return self._visible(row, current.client_app_id)

    @staticmethod
    def _visible(row: Namespace | None, client_app_id: uuid.UUID) -> NamespaceRead:
        if row is None or row.status is NamespaceStatus.PURGING:
            raise NamespaceNotFound
        return assert_belongs_to(NamespaceRead.model_validate(row), client_app_id)
