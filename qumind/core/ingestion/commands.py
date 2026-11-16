"""Collection and document use cases: one transaction per call, queued work after commit.

Lives in ``ingestion`` because it ties document writes to the index task; ``documents`` sits
below it and ``jobs`` above it (the queue is consumed through the ``TaskEnqueuer`` Protocol).

This is what the API layer talks to, so it never handles sessions, RLS contexts, or the queue.
Each call resolves ``client_app -> namespace`` (another client app's namespace, or one being
purged, is ``NamespaceNotFound``), sets the namespace RLS context, runs the service, commits,
and only then enqueues index and stored-file cleanup tasks (D18, D28). A request that rolls back
therefore enqueues nothing. A failed enqueue is logged, not raised: the data is committed, and the
sweeper re-enqueues pending documents and due outbox rows.
"""

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.db.rls import RlsContext, apply_rls_context
from qumind.core.db.session import Database
from qumind.core.documents.schemas import (
    CollectionRead,
    CollectionUpsert,
    DocumentUpsert,
    DocumentUpsertResult,
    FetchFollowUp,
    IndexFollowUp,
    StorageDeletionRead,
)
from qumind.core.documents.service import CleanupOutcome, DocumentService
from qumind.core.documents.tasks import DELETE_STORED_FILES_TASK, delete_files_task_args
from qumind.core.ingestion.parsers import resolve_media_type
from qumind.core.ingestion.tasks import (
    FETCH_FILE_TASK,
    INDEX_DOCUMENT_TASK,
    TaskEnqueuer,
    enqueue_after_commit,
    fetch_job_id,
    fetch_task_args,
    index_job_id,
    index_task_args,
)
from qumind.core.tenancy.service import NamespaceService


class DocumentCommands:
    def __init__(
        self,
        database: Database,
        service: DocumentService,
        queue: TaskEnqueuer,
        namespaces: NamespaceService | None = None,
    ) -> None:
        self._database = database
        self._service = service
        self._queue = queue
        self._namespaces = namespaces or NamespaceService()

    @asynccontextmanager
    async def _scope(
        self, client_app_id: uuid.UUID, namespace_key: str
    ) -> AsyncIterator[tuple[AsyncSession, uuid.UUID]]:
        async with self._database.unit_of_work(RlsContext(client_app_id=client_app_id)) as session:
            namespace = await self._namespaces.get_by_external_key(
                session, client_app_id, namespace_key
            )
            await apply_rls_context(
                session, RlsContext(client_app_id=client_app_id, namespace_id=namespace.id)
            )
            yield session, namespace.id

    async def put_collection(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        collection_key: str,
        data: CollectionUpsert,
    ) -> CollectionRead:
        async with self._scope(client_app_id, namespace_key) as (session, namespace_id):
            return await self._service.upsert_collection(
                session, namespace_id, collection_key, data
            )

    async def delete_collection(
        self, client_app_id: uuid.UUID, namespace_key: str, collection_key: str
    ) -> None:
        async with self._scope(client_app_id, namespace_key) as (session, namespace_id):
            deletion = await self._service.delete_collection(
                session, client_app_id, namespace_id, collection_key
            )
        await self._enqueue_cleanup(deletion)

    async def put_document(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        collection_key: str,
        document_key: str,
        data: DocumentUpsert,
    ) -> DocumentUpsertResult:
        async with self._scope(client_app_id, namespace_key) as (session, namespace_id):
            result = await self._service.upsert_document(
                session, client_app_id, namespace_id, collection_key, document_key, data
            )
        await self._enqueue_follow_up(namespace_id, result)
        return result

    async def attach_file(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        collection_key: str,
        document_key: str,
        *,
        data: bytes,
        content_type: str,
    ) -> DocumentUpsertResult:
        """Make an uploaded file the document's content source, then queue indexing.

        The media type is checked against the parser allow-list first (``UnsupportedMediaType``,
        415), so an unsupported upload opens no transaction.
        """
        media_type = resolve_media_type(content_type)
        async with self._scope(client_app_id, namespace_key) as (session, namespace_id):
            result = await self._service.attach_file(
                session,
                client_app_id,
                namespace_id,
                collection_key,
                document_key,
                data=data,
                mime_type=media_type.value,
            )
        await self._enqueue_follow_up(namespace_id, result)
        return result

    async def request_fetch(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        collection_key: str,
        document_key: str,
        url: str,
    ) -> DocumentUpsertResult:
        """Make an HTTPS URL the document's content source, then queue the one-time fetch (D29).

        A frozen namespace accepts the request. The fetch task, not this call, downloads the
        file, so no network I/O happens here and the URL is never logged.
        """
        async with self._scope(client_app_id, namespace_key) as (session, namespace_id):
            result = await self._service.request_fetch(
                session, client_app_id, namespace_id, collection_key, document_key, url
            )
        await self._enqueue_follow_up(namespace_id, result)
        return result

    async def delete_document(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        collection_key: str,
        document_key: str,
    ) -> None:
        async with self._scope(client_app_id, namespace_key) as (session, namespace_id):
            deletion = await self._service.delete_document(
                session, client_app_id, namespace_id, collection_key, document_key
            )
        await self._enqueue_cleanup(deletion)

    async def delete_stored_files(
        self, namespace_id: uuid.UUID, storage_deletion_id: uuid.UUID
    ) -> CleanupOutcome:
        """Worker entry for the ``delete_stored_files`` task (D18).

        Runs in the task's own namespace context (``app.namespace_id`` only, D24). A failed delete
        is recorded on the outbox row and committed here, so the sweeper retries it later.
        """
        async with self._database.unit_of_work(RlsContext(namespace_id=namespace_id)) as session:
            return await self._service.delete_stored_files(
                session, namespace_id, storage_deletion_id
            )

    async def _enqueue_follow_up(
        self, namespace_id: uuid.UUID, result: DocumentUpsertResult
    ) -> None:
        match result.follow_up:
            case IndexFollowUp(content_hash=content_hash):
                await enqueue_after_commit(
                    self._queue,
                    INDEX_DOCUMENT_TASK,
                    index_task_args(namespace_id, result.document_id, content_hash),
                    job_id=index_job_id(result.document_id, content_hash),
                )
            case FetchFollowUp(file_id=file_id):
                await enqueue_after_commit(
                    self._queue,
                    FETCH_FILE_TASK,
                    fetch_task_args(namespace_id, file_id),
                    job_id=fetch_job_id(file_id),
                )
            case None:
                pass

    async def _enqueue_cleanup(self, deletion: StorageDeletionRead) -> None:
        await enqueue_after_commit(
            self._queue,
            DELETE_STORED_FILES_TASK,
            delete_files_task_args(deletion.namespace_id, deletion.id),
        )
