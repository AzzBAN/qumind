"""Structural types for the persistence collaborators of the documents module.

``DocumentService`` and ``StoredFileCleanup`` depend on these Protocols, not on the repos in
``repo.py``, so tests can substitute fakes. ``WriteFence`` is the D17 namespace write fence.
"""

import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any, Protocol

from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.documents.models import (
    Collection,
    Document,
    DocumentFile,
    DocumentFileOrigin,
    DocumentFileStatus,
    StorageDeletion,
)
from qumind.core.documents.schemas import DocumentChanges

type WriteFence = Callable[[AsyncSession, uuid.UUID], Awaitable[None]]


class CollectionStore(Protocol):
    async def upsert(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        external_key: str,
        *,
        title: str | None,
        clear_title: bool = False,
        metadata: dict[str, Any] | None,
    ) -> Collection: ...

    async def get_by_key(
        self, session: AsyncSession, namespace_id: uuid.UUID, external_key: str
    ) -> Collection | None: ...

    async def delete(
        self, session: AsyncSession, namespace_id: uuid.UUID, collection_id: uuid.UUID
    ) -> bool: ...


class TopicDetacher(Protocol):
    """Satisfied by ``core.topics.service.TopicService``: drops a document's topic links and
    recounts their topics, before the document is deleted."""

    async def detach_document(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        *,
        collection_id: uuid.UUID,
        document_id: uuid.UUID,
    ) -> int: ...


class DocumentStore(Protocol):
    async def acquire_indexing_lock(
        self, session: AsyncSession, namespace_id: uuid.UUID, document_id: uuid.UUID
    ) -> None: ...

    async def get_by_key(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        collection_id: uuid.UUID,
        external_key: str,
        *,
        for_update: bool = False,
    ) -> Document | None: ...

    async def insert_if_absent(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        collection_id: uuid.UUID,
        external_key: str,
        *,
        path: list[dict[str, Any]],
        title: str | None,
        metadata: dict[str, Any],
        content_hash: str | None,
        source_updated_at: datetime | None,
    ) -> Document | None: ...

    async def apply_changes(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        document_id: uuid.UUID,
        changes: DocumentChanges,
    ) -> Document | None: ...

    async def delete(
        self, session: AsyncSession, namespace_id: uuid.UUID, document_id: uuid.UUID
    ) -> bool: ...


class DocumentFileStore(Protocol):
    async def get_current(
        self, session: AsyncSession, namespace_id: uuid.UUID, document_id: uuid.UUID
    ) -> DocumentFile | None: ...

    async def supersede_current(
        self, session: AsyncSession, namespace_id: uuid.UUID, document_id: uuid.UUID
    ) -> bool: ...

    async def insert(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        document_id: uuid.UUID,
        *,
        file_id: uuid.UUID,
        origin: DocumentFileOrigin,
        storage_key: str,
        mime_type: str,
        size_bytes: int,
        content_hash: str,
        status: DocumentFileStatus = DocumentFileStatus.STORED,
    ) -> DocumentFile: ...

    async def insert_pending_fetch(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        document_id: uuid.UUID,
        *,
        file_id: uuid.UUID,
        storage_key: str,
        source_url: str,
    ) -> DocumentFile: ...

    async def mark_stored(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        file_id: uuid.UUID,
        *,
        content_hash: str,
        size_bytes: int,
        mime_type: str,
        source_url: str,
    ) -> bool: ...

    async def mark_failed(
        self, session: AsyncSession, namespace_id: uuid.UUID, file_id: uuid.UUID
    ) -> bool: ...

    async def reset_to_pending(
        self, session: AsyncSession, namespace_id: uuid.UUID, file_id: uuid.UUID
    ) -> bool: ...


class StorageDeletionStore(Protocol):
    async def insert(
        self, session: AsyncSession, namespace_id: uuid.UUID, storage_prefix: str
    ) -> StorageDeletion: ...

    async def get(
        self, session: AsyncSession, namespace_id: uuid.UUID, deletion_id: uuid.UUID
    ) -> StorageDeletion | None: ...

    async def record_failure(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        deletion_id: uuid.UUID,
        *,
        error: str,
        next_attempt_at: datetime,
    ) -> StorageDeletion | None: ...

    async def delete(
        self, session: AsyncSession, namespace_id: uuid.UUID, deletion_id: uuid.UUID
    ) -> bool: ...
