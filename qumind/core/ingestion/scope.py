"""Request scope shared by the collection and document use cases: resolve ``client_app ->
namespace`` and set the namespace RLS context inside one transaction."""

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.db.rls import RlsContext, apply_rls_context
from qumind.core.db.session import Database
from qumind.core.tenancy.service import NamespaceService


@asynccontextmanager
async def namespace_scope(
    database: Database,
    namespaces: NamespaceService,
    client_app_id: uuid.UUID,
    namespace_key: str,
) -> AsyncIterator[tuple[AsyncSession, uuid.UUID]]:
    """Yield ``(session, namespace_id)``. Another client app's namespace, a missing one, and one
    being purged all raise ``NamespaceNotFound`` (404, never 403)."""
    async with database.unit_of_work(RlsContext(client_app_id=client_app_id)) as session:
        namespace = await namespaces.get_by_external_key(session, client_app_id, namespace_key)
        await apply_rls_context(
            session, RlsContext(client_app_id=client_app_id, namespace_id=namespace.id)
        )
        yield session, namespace.id
