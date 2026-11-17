"""Namespace use cases: one client-app-context transaction per call.

This is what the API layer talks to, so it never handles sessions or RLS contexts.
"""

import uuid

from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.errors import QueueUnavailable
from qumind.core.observability import get_logger
from qumind.core.tenancy.schemas import NamespaceRead
from qumind.core.tenancy.service import NamespaceService
from qumind.core.tenancy.tasks import (
    PURGE_NAMESPACE_TASK,
    PurgeEnqueuer,
    purge_args,
    purge_job_id,
)

_log = get_logger(__name__)


class NamespaceCommands:
    def __init__(
        self,
        database: Database,
        *,
        queue: PurgeEnqueuer,
        service: NamespaceService | None = None,
    ) -> None:
        self._database = database
        self._queue = queue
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

    async def purge(self, client_app_id: uuid.UUID, external_key: str) -> None:
        """Start the purge: flip to ``purging``, commit, then enqueue the worker task.

        A failed enqueue is logged, not raised: the namespace is already ``purging`` and the
        worker's resume scan enqueues it again.
        """
        async with self._database.unit_of_work(RlsContext(client_app_id=client_app_id)) as session:
            namespace = await self._service.begin_purge(session, client_app_id, external_key)
        try:
            await self._queue.enqueue(
                PURGE_NAMESPACE_TASK,
                purge_args(client_app_id, namespace.id),
                job_id=purge_job_id(namespace.id),
            )
        except QueueUnavailable:
            _log.warning("purge_enqueue_failed", namespace_id=str(namespace.id))
