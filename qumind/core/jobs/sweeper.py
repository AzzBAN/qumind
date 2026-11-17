"""The sweeper: re-enqueues work the queue may have lost, and bounds pending fetches (B16).

The ``SECURITY DEFINER`` functions of migration 0008 name the due items across namespaces and
return only ``(id, namespace_id)``. Each item is then handled in its own RLS context
(``app.namespace_id`` only, D24); the sweeper never sees row content outside one. Enqueues use
the deterministic queue IDs of the producers, so a sweep that races a live task is dropped by
the queue's deduplication (D28) instead of duplicating work.

* due ``storage_deletion`` rows (D18): re-enqueue ``delete_stored_files``;
* documents ``pending`` past a configured age (D28): re-enqueue the index task when
  ``content_hash`` is set, or the fetch task when the current source is a ``pending`` fetch,
  otherwise nothing (D29);
* fetches ``pending`` past the expiry age (C3): park as ``fetch_failed`` instead of re-enqueueing
  forever;
* jobs ``queued`` past a configured age, or ``running`` past the lease (job timeout plus grace,
  i.e. a crashed worker): re-enqueue ``run_job``;
* due webhook deliveries: re-enqueue ``deliver_webhook``;
* ``purging`` namespaces: re-enqueue ``purge_namespace`` (crash or lost task; privileged role).

``purging`` namespaces are skipped by the SQL functions themselves.
"""

import uuid
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from datetime import timedelta
from typing import Protocol

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql.elements import TextClause

from qumind.core.config import DEFAULT_JOB_TIMEOUT_S, SweepSettings
from qumind.core.db.rls import RlsContext
from qumind.core.documents.models import (
    Document,
    DocumentFile,
    DocumentFileOrigin,
    DocumentFileStatus,
)
from qumind.core.documents.repo import DocumentFileRepo, DocumentRepo
from qumind.core.documents.tasks import (
    DELETE_STORED_FILES_TASK,
    delete_files_job_id,
    delete_files_task_args,
)
from qumind.core.errors import QumindError
from qumind.core.ingestion.source_fetch import FetchResult
from qumind.core.ingestion.tasks import (
    FETCH_FILE_TASK,
    INDEX_DOCUMENT_TASK,
    TaskEnqueuer,
    fetch_job_id,
    fetch_task_args,
    index_job_id,
    index_task_args,
)
from qumind.core.jobs.tasks import (
    DELIVER_WEBHOOK_TASK,
    RUN_JOB_TASK,
    run_job_args,
    run_job_queue_id,
    webhook_args,
    webhook_queue_id,
)
from qumind.core.observability import get_logger

__all__ = ["SweepItem", "SweepRepo", "SweepReport", "Sweeper"]

_log = get_logger(__name__)

_SQL_STORAGE = text("SELECT id, namespace_id FROM sweep_due_storage_deletions(:limit)")
_SQL_PENDING = text(
    "SELECT id, namespace_id FROM sweep_stale_pending_documents(:older, :expire, :limit)"
)
_SQL_EXPIRED = text("SELECT id, namespace_id FROM sweep_expired_pending_fetches(:expire, :limit)")
_SQL_QUEUED = text(
    "SELECT id, namespace_id FROM sweep_stale_queued_jobs(:queued, :running, :limit)"
)
_SQL_WEBHOOKS = text("SELECT id, namespace_id FROM sweep_due_webhook_deliveries(:limit)")

# Per-item failures that must not stop the rest of the sweep (logged, retried next sweep).
_ITEM_ERRORS = (QumindError, SQLAlchemyError, OSError)


@dataclass(frozen=True, slots=True)
class SweepItem:
    id: uuid.UUID
    namespace_id: uuid.UUID


@dataclass(frozen=True, slots=True)
class SweepReport:
    storage_deletions: int = 0
    pending_documents: int = 0
    expired_fetches: int = 0
    queued_jobs: int = 0
    webhook_deliveries: int = 0
    purges_resumed: int = 0


class PurgeResumer(Protocol):
    """Satisfied by ``core.tenancy.purge.PurgeResumeScan`` (app role, D24)."""

    async def resume_purges(self) -> int: ...


class ControlPlane(Protocol):
    def control_plane_session(self) -> AbstractAsyncContextManager[AsyncSession]: ...


class UnitOfWork(Protocol):
    def unit_of_work(self, context: RlsContext) -> AbstractAsyncContextManager[AsyncSession]: ...


class SweepDatabase(ControlPlane, UnitOfWork, Protocol):
    """Satisfied by ``Database``."""


class FetchExpirer(Protocol):
    """Satisfied by ``SourceFetchService``."""

    async def expire_fetch(self, namespace_id: uuid.UUID, file_id: uuid.UUID) -> FetchResult: ...


class PendingDocuments(Protocol):
    """Satisfied by ``DocumentRepo``."""

    async def get_by_id(
        self, session: AsyncSession, namespace_id: uuid.UUID, document_id: uuid.UUID
    ) -> Document | None: ...


class PendingFiles(Protocol):
    """Satisfied by ``DocumentFileRepo``."""

    async def get_current(
        self, session: AsyncSession, namespace_id: uuid.UUID, document_id: uuid.UUID
    ) -> DocumentFile | None: ...


class SweepRepo:
    """Calls the five sweeper functions. No RLS context is needed (or set) for these reads."""

    def __init__(self, db: ControlPlane) -> None:
        self._db = db

    async def due_storage_deletions(self, limit: int) -> list[SweepItem]:
        return await self._call(_SQL_STORAGE, {"limit": limit})

    async def stale_pending_documents(
        self, older_than: timedelta, expire_after: timedelta, limit: int
    ) -> list[SweepItem]:
        params = {"older": older_than, "expire": expire_after, "limit": limit}
        return await self._call(_SQL_PENDING, params)

    async def expired_pending_fetches(self, expire_after: timedelta, limit: int) -> list[SweepItem]:
        return await self._call(_SQL_EXPIRED, {"expire": expire_after, "limit": limit})

    async def stale_queued_jobs(
        self, queued_older_than: timedelta, running_older_than: timedelta, limit: int
    ) -> list[SweepItem]:
        params = {"queued": queued_older_than, "running": running_older_than, "limit": limit}
        return await self._call(_SQL_QUEUED, params)

    async def due_webhook_deliveries(self, limit: int) -> list[SweepItem]:
        return await self._call(_SQL_WEBHOOKS, {"limit": limit})

    async def _call(self, statement: TextClause, params: dict[str, object]) -> list[SweepItem]:
        async with self._db.control_plane_session() as session:
            rows = (await session.execute(statement, params)).all()
        return [SweepItem(id=row.id, namespace_id=row.namespace_id) for row in rows]


@dataclass(frozen=True, slots=True)
class _PendingWork:
    """What a ``pending`` document still needs, read in its namespace's RLS context."""

    index_hash: str | None = None
    fetch_file_id: uuid.UUID | None = None


class Sweeper:
    def __init__(
        self,
        *,
        scan: SweepRepo,
        db: UnitOfWork,
        queue: TaskEnqueuer,
        fetches: FetchExpirer,
        settings: SweepSettings,
        job_timeout_s: float = DEFAULT_JOB_TIMEOUT_S,
        documents: PendingDocuments | None = None,
        files: PendingFiles | None = None,
        purges: PurgeResumer | None = None,
    ) -> None:
        self._scan = scan
        self._db = db
        self._queue = queue
        self._fetches = fetches
        self._settings = settings
        self._job_timeout_s = job_timeout_s
        self._documents: PendingDocuments = documents or DocumentRepo()
        self._files: PendingFiles = files or DocumentFileRepo()
        self._purges = purges

    async def sweep(self) -> SweepReport:
        limit = self._settings.batch_limit
        s = self._settings
        queued_age = timedelta(seconds=s.stale_queued_job_age_s)
        running_lease = timedelta(seconds=self._job_timeout_s + s.job_lease_grace_s)
        pending_age = timedelta(seconds=s.stale_pending_age_s)
        expire_age = timedelta(seconds=s.pending_fetch_expire_s)
        report = SweepReport(
            storage_deletions=await self._each(
                await self._scan.due_storage_deletions(limit), self._requeue_deletion
            ),
            pending_documents=await self._each(
                await self._scan.stale_pending_documents(pending_age, expire_age, limit),
                self._requeue_pending_document,
            ),
            expired_fetches=await self._each(
                await self._scan.expired_pending_fetches(expire_age, limit), self._expire_fetch
            ),
            queued_jobs=await self._each(
                await self._scan.stale_queued_jobs(queued_age, running_lease, limit),
                self._requeue_job,
            ),
            webhook_deliveries=await self._each(
                await self._scan.due_webhook_deliveries(limit), self._requeue_webhook
            ),
            purges_resumed=await self._resume_purges(),
        )
        _log.info("sweep_done", **{k: getattr(report, k) for k in report.__slots__})
        return report

    async def _resume_purges(self) -> int:
        if self._purges is None:
            return 0
        try:
            return await self._purges.resume_purges()
        except _ITEM_ERRORS as error:
            _log.warning("purge_resume_failed", error_type=type(error).__name__)
            return 0

    async def _each(
        self, items: list[SweepItem], handle: Callable[[SweepItem], Awaitable[bool]]
    ) -> int:
        """Handle each item on its own; count the ones that did work. A failure is logged."""
        done = 0
        for item in items:
            try:
                done += 1 if await handle(item) else 0
            except _ITEM_ERRORS as error:
                _log.warning(
                    "sweep_item_failed",
                    namespace_id=str(item.namespace_id),
                    item_id=str(item.id),
                    error_type=type(error).__name__,
                )
        return done

    async def _requeue_deletion(self, item: SweepItem) -> bool:
        return await self._queue.enqueue(
            DELETE_STORED_FILES_TASK,
            delete_files_task_args(item.namespace_id, item.id),
            job_id=delete_files_job_id(item.id),
        )

    async def _requeue_pending_document(self, item: SweepItem) -> bool:
        work = await self._pending_work(item)
        if work.index_hash is not None:
            return await self._queue.enqueue(
                INDEX_DOCUMENT_TASK,
                index_task_args(item.namespace_id, item.id, work.index_hash),
                job_id=index_job_id(item.id, work.index_hash),
            )
        if work.fetch_file_id is not None:
            return await self._queue.enqueue(
                FETCH_FILE_TASK,
                fetch_task_args(item.namespace_id, work.fetch_file_id),
                job_id=fetch_job_id(work.fetch_file_id),
            )
        return False

    async def _pending_work(self, item: SweepItem) -> _PendingWork:
        async with self._db.unit_of_work(RlsContext(namespace_id=item.namespace_id)) as session:
            document = await self._documents.get_by_id(session, item.namespace_id, item.id)
            if document is None:
                return _PendingWork()
            if document.content_hash is not None:
                return _PendingWork(index_hash=document.content_hash)
            source = await self._files.get_current(session, item.namespace_id, item.id)
        is_pending_fetch = (
            source is not None
            and source.origin == DocumentFileOrigin.FETCH
            and source.status == DocumentFileStatus.PENDING
        )
        return _PendingWork(fetch_file_id=source.id if is_pending_fetch and source else None)

    async def _expire_fetch(self, item: SweepItem) -> bool:
        await self._fetches.expire_fetch(item.namespace_id, item.id)
        return True

    async def _requeue_job(self, item: SweepItem) -> bool:
        return await self._queue.enqueue(
            RUN_JOB_TASK,
            run_job_args(item.namespace_id, item.id),
            job_id=run_job_queue_id(item.id),
        )

    async def _requeue_webhook(self, item: SweepItem) -> bool:
        return await self._queue.enqueue(
            DELIVER_WEBHOOK_TASK,
            webhook_args(item.namespace_id, item.id),
            job_id=webhook_queue_id(item.id),
        )
