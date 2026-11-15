"""Namespace use cases: one client-app-context transaction per call.

This is what the API layer talks to, so it never handles sessions or RLS contexts.
"""

import uuid

from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.tenancy.schemas import NamespaceRead
from qumind.core.tenancy.service import NamespaceService


class NamespaceCommands:
    def __init__(self, database: Database, service: NamespaceService | None = None) -> None:
        self._database = database
        self._service = service or NamespaceService()

    async def put(self, client_app_id: uuid.UUID, external_key: str) -> NamespaceRead:
        async with self._database.unit_of_work(RlsContext(client_app_id=client_app_id)) as session:
            return await self._service.put_namespace(session, client_app_id, external_key)

    async def freeze(self, client_app_id: uuid.UUID, external_key: str) -> NamespaceRead:
        async with self._database.unit_of_work(RlsContext(client_app_id=client_app_id)) as session:
            return await self._service.freeze(session, client_app_id, external_key)

    async def unfreeze(self, client_app_id: uuid.UUID, external_key: str) -> NamespaceRead:
        async with self._database.unit_of_work(RlsContext(client_app_id=client_app_id)) as session:
            return await self._service.unfreeze(session, client_app_id, external_key)
