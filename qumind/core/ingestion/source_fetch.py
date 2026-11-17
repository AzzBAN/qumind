"""Fetch use case (spec D29, plan P1-30e): download one URL once and store it as the source.

``SourceFetchService.fetch_source(namespace_id, file_id)`` runs in three phases, so no database
transaction is open while the network is used:

1. **Claim** (fenced read transaction): the ``document_file`` row must exist, still be the
   document's current source, and still be ``pending``. Otherwise the run is a no-op
   (``missing``, ``stale``, ``already_done``) and downloads nothing.
2. **Download** (no transaction): one fetch through the egress guard (``UrlFetcher``).
3. **Store or park** (one fenced transaction): lock the document row, then the file row, and
   re-check that the row is still current and ``pending``. If so, write the object under the
   row's pre-assigned key, mark the row ``stored`` with its hash, size, and media type, and set
   ``document.content_hash``; indexing is enqueued after commit. If a newer source superseded
   the row (or the document was deleted) while downloading, nothing is written. The object is
   written inside the fenced transaction, so a purge or delete cannot race it into an orphan
   outside a deleted prefix.

Failures: a permanent one (blocked URL, bad status, too large, empty, unsupported type) parks
the row ``failed`` and the document ``failed`` with a client-safe ``index_error`` at once; a
transient one (a download failure or an object-store write failure, reported as
``FetchTransient``) propagates for the queue to retry until ``is_final_attempt``, then parks as
``fetch_failed``. The previously indexed version keeps serving throughout. Parking only
happens while the row is still current. A purging namespace aborts every phase
(``NamespacePurging``). The URL may carry a signature: it is never logged, returned, or put in
``index_error`` (the fetcher logs the host only).
"""

import uuid
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final, Protocol

from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.db.rls import RlsContext
from qumind.core.documents.errors import EmptyFile, FileStoreWriteFailed, FileTooLarge
from qumind.core.documents.models import Document, DocumentFile, DocumentFileStatus
from qumind.core.documents.repo import DocumentFileRepo, DocumentRepo
from qumind.core.documents.schemas import DocumentChanges
from qumind.core.documents.sources import ContentSources
from qumind.core.errors import QumindError
from qumind.core.ingestion.errors import (
    FetchBlocked,
    FetchFailed,
    FetchReason,
    FetchTransient,
    UnsupportedMediaType,
    index_error_payload,
)
from qumind.core.ingestion.fetcher import FetchedFile
from qumind.core.ingestion.tasks import (
    INDEX_DOCUMENT_TASK,
    TaskEnqueuer,
    enqueue_after_commit,
    index_job_id,
    index_task_args,
)
from qumind.core.observability import get_logger
from qumind.core.tenancy.service import acquire_write_fence

__all__ = ["FetchOutcome", "FetchResult", "SourceFetchService"]

_log = get_logger(__name__)

# Permanent failures: retrying cannot help, so the fetch parks at once.
_PERMANENT: Final = (FetchBlocked, FetchFailed, FileTooLarge, EmptyFile, UnsupportedMediaType)


class FetchOutcome(StrEnum):
    STORED = "stored"
    FAILED = "failed"  # parked: the row and the document are ``failed``
    STALE = "stale"  # no-op: a newer source superseded this fetch
    MISSING = "missing"  # no-op: the row (or its document) does not exist in this namespace
    ALREADY_DONE = "already_done"  # no-op: the row is no longer pending (stored or failed)


@dataclass(frozen=True, slots=True)
class FetchResult:
    outcome: FetchOutcome
    error_code: str | None = None


class UnitOfWork(Protocol):
    def unit_of_work(self, context: RlsContext) -> AbstractAsyncContextManager[AsyncSession]: ...


class ContentFetcher(Protocol):
    """Satisfied by ``UrlFetcher``; raises the fetch, size, empty, and media-type errors."""

    async def fetch(self, url: str) -> FetchedFile: ...


class FetchDocumentStore(Protocol):
    async def get_by_id(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        document_id: uuid.UUID,
        *,
        for_update: bool = False,
    ) -> Document | None: ...

    async def apply_changes(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        document_id: uuid.UUID,
        changes: DocumentChanges,
    ) -> Document | None: ...

    async def mark_fetch_failed(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        document_id: uuid.UUID,
        *,
        index_error: dict[str, Any],
    ) -> bool: ...


class FetchFileStore(Protocol):
    async def get(
        self, session: AsyncSession, namespace_id: uuid.UUID, file_id: uuid.UUID
    ) -> DocumentFile | None: ...

    async def get_for_update(
        self, session: AsyncSession, namespace_id: uuid.UUID, file_id: uuid.UUID
    ) -> DocumentFile | None: ...


@dataclass(frozen=True, slots=True)
class _Claim:
    document_id: uuid.UUID
    url: str  # never logged or returned


@dataclass(frozen=True, slots=True)
class _Locked:
    """The document and file rows, locked in the D29 order, for the store or park step."""

    document: Document
    file: DocumentFile


def _no_op(file: DocumentFile | None) -> FetchResult | None:
    """The outcome when the row can no longer be fetched into, else ``None``."""
    if file is None:
        return FetchResult(FetchOutcome.MISSING)
    if file.superseded_at is not None:
        return FetchResult(FetchOutcome.STALE)
    if file.status != DocumentFileStatus.PENDING:
        return FetchResult(FetchOutcome.ALREADY_DONE)
    return None


class SourceFetchService:
    def __init__(
        self,
        *,
        db: UnitOfWork,
        fetcher: ContentFetcher,
        sources: ContentSources,
        queue: TaskEnqueuer,
        documents: FetchDocumentStore | None = None,
        files: FetchFileStore | None = None,
        fence: Callable[..., Any] = acquire_write_fence,
    ) -> None:
        self._db = db
        self._fetcher = fetcher
        self._sources = sources
        self._queue = queue
        self._documents: FetchDocumentStore = documents or DocumentRepo()
        self._files: FetchFileStore = files or DocumentFileRepo()
        self._fence = fence

    async def fetch_source(
        self, namespace_id: uuid.UUID, file_id: uuid.UUID, *, is_final_attempt: bool = True
    ) -> FetchResult:
        claim = await self._claim(namespace_id, file_id)
        if isinstance(claim, FetchResult):
            return claim
        try:
            fetched = await self._fetcher.fetch(claim.url)
        except _PERMANENT as error:
            return await self._park(namespace_id, claim, file_id, error)
        except FetchTransient as error:
            if not is_final_attempt:
                raise
            final = FetchFailed(error.reason, http_status=error.http_status)
            return await self._park(namespace_id, claim, file_id, final)
        try:
            return await self._store(namespace_id, claim, file_id, fetched)
        except FileStoreWriteFailed as error:
            # The file store failed inside the swap (nothing was committed). Retry until the
            # final attempt, then park generically so the row cannot stay ``pending`` (C2).
            if not is_final_attempt:
                raise FetchTransient(FetchReason.STORAGE_FAILED) from error
            _log.warning(
                "fetch_store_failed",
                namespace_id=str(namespace_id),
                file_id=str(file_id),
                error_type=type(error).__name__,
            )
            failed = FetchFailed(FetchReason.STORAGE_FAILED)
            return await self._park(namespace_id, claim, file_id, failed)

    async def expire_fetch(self, namespace_id: uuid.UUID, file_id: uuid.UUID) -> FetchResult:
        """Park a fetch that stayed ``pending`` past the sweeper's expiry age (C3).

        Same locked park step as a permanent failure, so a fetch that finished, was superseded,
        or was deleted meanwhile is left alone.
        """
        claim = await self._claim(namespace_id, file_id)
        if isinstance(claim, FetchResult):
            return claim
        return await self._park(namespace_id, claim, file_id, FetchFailed(FetchReason.EXPIRED))

    async def _claim(self, namespace_id: uuid.UUID, file_id: uuid.UUID) -> _Claim | FetchResult:
        async with self._db.unit_of_work(RlsContext(namespace_id=namespace_id)) as session:
            await self._fence(session, namespace_id)
            file = await self._files.get(session, namespace_id, file_id)
            skipped = _no_op(file)
            if skipped is not None:
                return skipped
            if file is None or file.source_url is None:  # unreachable: _no_op and the CHECK
                return FetchResult(FetchOutcome.MISSING)
            return _Claim(document_id=file.document_id, url=file.source_url)

    async def _lock(
        self, session: AsyncSession, namespace_id: uuid.UUID, claim: _Claim, file_id: uuid.UUID
    ) -> _Locked | FetchResult:
        """Document row first, then file row: the order ``PUT`` and ``POST`` use (D29)."""
        document = await self._documents.get_by_id(
            session, namespace_id, claim.document_id, for_update=True
        )
        if document is None:
            return FetchResult(FetchOutcome.MISSING)
        file = await self._files.get_for_update(session, namespace_id, file_id)
        skipped = _no_op(file)
        if skipped is not None or file is None:
            return skipped or FetchResult(FetchOutcome.MISSING)
        return _Locked(document, file)

    async def _store(
        self, namespace_id: uuid.UUID, claim: _Claim, file_id: uuid.UUID, fetched: FetchedFile
    ) -> FetchResult:
        async with self._db.unit_of_work(RlsContext(namespace_id=namespace_id)) as session:
            await self._fence(session, namespace_id)
            locked = await self._lock(session, namespace_id, claim, file_id)
            if isinstance(locked, FetchResult):
                return locked  # superseded or deleted while downloading: nothing is written
            content_hash = await self._sources.complete_fetch(
                session,
                namespace_id,
                locked.file,
                data=fetched.data,
                mime_type=fetched.media_type.value,
            )
            applied = await self._documents.apply_changes(
                session, namespace_id, claim.document_id, DocumentChanges(content_hash=content_hash)
            )
            if applied is None:  # unreachable: the document row is locked
                msg = "apply_changes matched no document inside the locked fetch swap"
                raise RuntimeError(msg)
        _log.info("fetch_stored", namespace_id=str(namespace_id), file_id=str(file_id))
        await enqueue_after_commit(
            self._queue,
            INDEX_DOCUMENT_TASK,
            index_task_args(namespace_id, claim.document_id, content_hash),
            job_id=index_job_id(claim.document_id, content_hash),
        )
        return FetchResult(FetchOutcome.STORED)

    async def _park(
        self,
        namespace_id: uuid.UUID,
        claim: _Claim,
        file_id: uuid.UUID,
        error: QumindError,
    ) -> FetchResult:
        async with self._db.unit_of_work(RlsContext(namespace_id=namespace_id)) as session:
            await self._fence(session, namespace_id)
            locked = await self._lock(session, namespace_id, claim, file_id)
            if isinstance(locked, FetchResult):
                return locked  # a newer source owns the document now: record nothing
            if not await self._sources.fail_fetch(session, namespace_id, file_id):
                msg = "fail_fetch matched no row inside the locked fetch swap"
                raise RuntimeError(msg)
            marked = await self._documents.mark_fetch_failed(
                session, namespace_id, claim.document_id, index_error=index_error_payload(error)
            )
            if not marked:
                msg = "mark_fetch_failed matched no document inside the locked fetch swap"
                raise RuntimeError(msg)
        _log.warning(
            "fetch_failed", namespace_id=str(namespace_id), file_id=str(file_id), code=error.code
        )
        return FetchResult(FetchOutcome.FAILED, error_code=error.code)
