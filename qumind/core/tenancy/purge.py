"""Namespace purge: the hard delete of everything a namespace owns (spec §6.13; D15, D17, D24).

The API only flips the namespace to ``purging`` (``NamespaceService.begin_purge``) and enqueues
``purge_namespace``. The worker task calls ``PurgeService.purge`` on the privileged (owner)
database role, with every statement also filtering ``namespace_id`` explicitly. Every step is
idempotent and runs again on each retry; the namespace row (``purging``) is the only progress
marker, so a crash anywhere resumes from the top:

1. Cancel ``queued`` jobs and drop ``pending`` webhook deliveries (no webhook is sent).
2. Wait for ``running`` jobs, bounded by the newest attempt's lease (job timeout plus grace).
   A wait is a ``PurgeDeferred``, never a sleep: the task is re-run after ``defer_s``.
3. Delete phase, one transaction: take ``FOR UPDATE`` on the namespace row (it waits for every
   in-flight ``FOR SHARE`` writer; later writers then see ``purging`` or no row and abort),
   then hard-delete every namespaced row, children first.
4. Delete the namespace's stored files (idempotent), then the namespace row itself.

Raw SQL over ``PURGE_TABLES`` on purpose: importing the ORM models of other modules here would
make ``core.tenancy`` depend on them (``core.jobs`` already imports ``core.tenancy``). Guard
tests keep the list equal to the schema.
"""

import uuid
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import Final, Protocol

from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.config import PurgeSettings
from qumind.core.db.rls import RlsContext
from qumind.core.errors import QueueUnavailable, QumindError
from qumind.core.observability import get_logger
from qumind.core.tenancy.models import NamespaceStatus
from qumind.core.tenancy.tasks import (
    PURGE_NAMESPACE_TASK,
    PurgeEnqueuer,
    purge_args,
    purge_job_id,
)

__all__ = [
    "PURGE_TABLES",
    "PurgeDeferred",
    "PurgeResumeScan",
    "PurgeService",
    "PurgeStateError",
]

_log = get_logger(__name__)

# Children first: every foreign key between these tables (and to ``namespace``) is RESTRICT or
# an in-namespace CASCADE, so a child always precedes its parent.
PURGE_TABLES: Final[tuple[str, ...]] = (
    "usage_event",
    "webhook_delivery",
    "storage_deletion",
    "topic_chunk",
    "topic_alias",
    "topic",
    "chunk",
    "document_file",
    "document",
    "collection",
    "job",
)

_LOCK_NOT_AVAILABLE = "55P03"
_FOREIGN_KEY_VIOLATION = "23503"

_SQL_CANCEL_QUEUED = text(
    "UPDATE job SET status = 'cancelled', finished_at = now(), updated_at = now() "
    "WHERE namespace_id = :ns AND status = 'queued'"
)
_SQL_DROP_PENDING_DELIVERIES = text(
    "DELETE FROM webhook_delivery WHERE namespace_id = :ns AND status = 'pending'"
)
_SQL_RUNNING = text(
    "SELECT count(*) AS running, EXTRACT(EPOCH FROM (max(started_at) "
    "+ make_interval(secs => CAST(:lease AS double precision)) - now())) AS remaining_s "
    "FROM job WHERE namespace_id = :ns AND status = 'running'"
)
_SQL_NAMESPACE_EXISTS = text(
    "SELECT 1 FROM namespace WHERE id = :ns AND client_app_id = :ca AND status = 'purging'"
)
_SQL_LOCK_NAMESPACE = text(
    "SELECT status FROM namespace WHERE id = :ns AND client_app_id = :ca FOR UPDATE"
)
_SQL_DELETE_NAMESPACE = text(
    "DELETE FROM namespace WHERE id = :ns AND client_app_id = :ca AND status = 'purging'"
)
_SQL_CLIENT_APPS = text("SELECT id FROM client_app")
_SQL_PURGING = text(
    "SELECT id FROM namespace WHERE client_app_id = :ca AND status = 'purging' ORDER BY id"
)
_DELETE_SQL: Final = {
    # Table names are the module constant above, never input.
    table: text(f"DELETE FROM {table} WHERE namespace_id = :ns")  # noqa: S608
    for table in PURGE_TABLES
}


class PurgeDeferred(Exception):  # noqa: N818  # control-flow signal, like RetryTask
    """The purge cannot go on yet (running jobs, a busy row, storage down): run it again."""

    def __init__(self, defer_s: float) -> None:
        super().__init__(f"purge deferred for {defer_s}s")
        self.defer_s = defer_s


class PurgeStateError(QumindError):
    """A namespace under purge is not in the ``purging`` state: a programming error."""

    code = "purge_state_invalid"
    default_message = "An internal error occurred"


class NamespaceFiles(Protocol):
    """Removes every stored file of a namespace; idempotent. Satisfied by
    ``core.documents.namespace_files.NamespaceFileRemover``."""

    async def delete_namespace_files(
        self, client_app_id: uuid.UUID, namespace_id: uuid.UUID
    ) -> None: ...


class UnitOfWork(Protocol):
    """Satisfied by ``Database`` (built on the privileged engine for purge)."""

    def unit_of_work(self, context: RlsContext) -> AbstractAsyncContextManager[AsyncSession]: ...

    def control_plane_session(self) -> AbstractAsyncContextManager[AsyncSession]: ...


@dataclass(frozen=True, slots=True)
class _RunningJobs:
    count: int
    remaining_s: float


def _is_lock_timeout(error: DBAPIError) -> bool:
    return getattr(error.orig, "sqlstate", None) == _LOCK_NOT_AVAILABLE


def _is_foreign_key_violation(error: DBAPIError) -> bool:
    return getattr(error.orig, "sqlstate", None) == _FOREIGN_KEY_VIOLATION


class PurgeService:
    def __init__(
        self,
        *,
        db: UnitOfWork,
        files: NamespaceFiles,
        settings: PurgeSettings,
        job_timeout_s: float,
        lease_grace_s: float,
    ) -> None:
        self._db = db
        self._files = files
        self._settings = settings
        self._lease_s = job_timeout_s + lease_grace_s

    async def purge(self, client_app_id: uuid.UUID, namespace_id: uuid.UUID) -> None:
        """Run the sequence to its end. Raises ``PurgeDeferred`` when it must wait."""
        if not await self._is_present(client_app_id, namespace_id):
            _log.info("purge_already_finished", namespace_id=str(namespace_id))
            return
        await self._cancel_queued_work(namespace_id)
        await self._wait_for_running_jobs(namespace_id)
        if not await self._delete_rows(client_app_id, namespace_id):
            return
        await self._delete_files(client_app_id, namespace_id)
        await self._delete_namespace_row(client_app_id, namespace_id)
        _log.info("purge_finished", namespace_id=str(namespace_id))

    @asynccontextmanager
    async def _transaction(self, namespace_id: uuid.UUID) -> AsyncIterator[AsyncSession]:
        """A namespace-context transaction whose lock waits are bounded; a timeout defers."""
        try:
            async with self._db.unit_of_work(RlsContext(namespace_id=namespace_id)) as session:
                await session.execute(
                    text("SELECT set_config('lock_timeout', :ms, true)"),
                    {"ms": f"{int(self._settings.lock_timeout_s * 1000)}ms"},
                )
                yield session
        except DBAPIError as error:
            if _is_lock_timeout(error):
                _log.info("purge_lock_timeout", namespace_id=str(namespace_id))
                raise PurgeDeferred(self._settings.poll_s) from error
            raise

    async def _is_present(self, client_app_id: uuid.UUID, namespace_id: uuid.UUID) -> bool:
        """Whether the namespace is ``purging`` under this client app (nothing is touched if not).

        An active or frozen namespace (a stale or forged message) is left alone entirely.
        """
        async with self._transaction(namespace_id) as session:
            found = await session.execute(
                _SQL_NAMESPACE_EXISTS, {"ns": namespace_id, "ca": client_app_id}
            )
            return found.first() is not None

    async def _cancel_queued_work(self, namespace_id: uuid.UUID) -> None:
        async with self._transaction(namespace_id) as session:
            params = {"ns": namespace_id}
            await session.execute(_SQL_CANCEL_QUEUED, params)
            await session.execute(_SQL_DROP_PENDING_DELIVERIES, params)

    async def _wait_for_running_jobs(self, namespace_id: uuid.UUID) -> None:
        async with self._transaction(namespace_id) as session:
            row = (
                await session.execute(_SQL_RUNNING, {"ns": namespace_id, "lease": self._lease_s})
            ).one()
        running = _RunningJobs(count=int(row.running), remaining_s=float(row.remaining_s or 0.0))
        if running.count == 0 or running.remaining_s <= 0:
            return
        _log.info("purge_waiting_for_running_jobs", namespace_id=str(namespace_id))
        raise PurgeDeferred(min(running.remaining_s, self._settings.poll_s))

    async def _delete_rows(self, client_app_id: uuid.UUID, namespace_id: uuid.UUID) -> bool:
        """The delete phase. ``False`` when the namespace row is already gone."""
        async with self._transaction(namespace_id) as session:
            status = (
                await session.execute(
                    _SQL_LOCK_NAMESPACE, {"ns": namespace_id, "ca": client_app_id}
                )
            ).scalar_one_or_none()
            if status is None:
                return False
            if status != NamespaceStatus.PURGING:
                raise PurgeStateError
            for table in PURGE_TABLES:
                await session.execute(_DELETE_SQL[table], {"ns": namespace_id})
        return True

    async def _delete_files(self, client_app_id: uuid.UUID, namespace_id: uuid.UUID) -> None:
        try:
            await self._files.delete_namespace_files(client_app_id, namespace_id)
        except (OSError, QumindError) as error:
            _log.warning(
                "purge_file_delete_failed",
                namespace_id=str(namespace_id),
                error_type=type(error).__name__,
            )
            raise PurgeDeferred(self._settings.poll_s) from error

    async def _delete_namespace_row(
        self, client_app_id: uuid.UUID, namespace_id: uuid.UUID
    ) -> None:
        try:
            async with self._transaction(namespace_id) as session:
                result = await session.execute(
                    _SQL_DELETE_NAMESPACE, {"ns": namespace_id, "ca": client_app_id}
                )
                if result.rowcount != 1:  # type: ignore[attr-defined]  # CursorResult on DML
                    raise PurgeStateError
        except DBAPIError as error:
            if not _is_foreign_key_violation(error):
                raise
            # A namespaced row landed after the delete phase: a write path skipped the fence.
            # The next run deletes it; the log is the alarm that the fence has a gap.
            _log.error("purge_late_row_detected", namespace_id=str(namespace_id))
            raise PurgeDeferred(self._settings.poll_s) from error


class PurgeResumeScan:
    """Re-enqueues the purge of every ``purging`` namespace (crash, lost task, queue outage).

    Runs on the app role (``qumind_app`` can read ``client_app``). Client apps come from the
    control plane; each one's ``purging`` namespaces are read in its own client-app context
    (D24 select policy). Enqueues are deduplicated by ``purge:{namespace_id}``.
    """

    def __init__(self, db: UnitOfWork, queue: PurgeEnqueuer) -> None:
        self._db = db
        self._queue = queue

    async def resume_purges(self) -> int:
        """How many purging namespaces were handed to the queue (already queued ones count)."""
        async with self._db.control_plane_session() as session:
            client_apps = list((await session.execute(_SQL_CLIENT_APPS)).scalars().all())
        resumed = 0
        for client_app_id in client_apps:
            try:
                resumed += await self._resume_client_app(client_app_id)
            except SQLAlchemyError:
                # One client app's failure must not hide the others' purging namespaces.
                _log.exception("purge_resume_scan_failed", client_app_id=str(client_app_id))
        return resumed

    async def _resume_client_app(self, client_app_id: uuid.UUID) -> int:
        async with self._db.unit_of_work(RlsContext(client_app_id=client_app_id)) as session:
            namespaces = list(
                (await session.execute(_SQL_PURGING, {"ca": client_app_id})).scalars().all()
            )
        resumed = 0
        for namespace_id in namespaces:
            resumed += 1 if await self._enqueue(client_app_id, namespace_id) else 0
        return resumed

    async def _enqueue(self, client_app_id: uuid.UUID, namespace_id: uuid.UUID) -> bool:
        try:
            await self._queue.enqueue(
                PURGE_NAMESPACE_TASK,
                purge_args(client_app_id, namespace_id),
                job_id=purge_job_id(namespace_id),
            )
        except QueueUnavailable:
            _log.warning("purge_resume_enqueue_failed", namespace_id=str(namespace_id))
            return False
        return True
