"""Read-only collection use cases for the API: indexing status counts and the topic listing.

Each call resolves ``client_app -> namespace`` (another client app's namespace is
``NamespaceNotFound``, so a read is a ``404`` exactly like a write) and then the collection
(``CollectionNotFound``). Frozen namespaces can be read. Nothing is written or enqueued.
"""

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Final

from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.db.session import Database
from qumind.core.documents.errors import CollectionNotFound
from qumind.core.documents.models import Collection, DocumentStatus
from qumind.core.documents.repo import CollectionRepo, DocumentRepo
from qumind.core.documents.status_repo import CollectionStatusRepo, FailedDocument
from qumind.core.ingestion.scope import namespace_scope
from qumind.core.tenancy.service import NamespaceService
from qumind.core.topics.listing import DEFAULT_PAGE_SIZE, TopicLister, TopicPage

__all__ = ["MAX_FAILED_DOCUMENTS", "CollectionReads", "CollectionStatusRead"]

MAX_FAILED_DOCUMENTS: Final = 20


@dataclass(frozen=True, slots=True)
class CollectionStatusRead:
    """Documents of a collection by indexing status, plus what is searchable now."""

    document_count: int
    pending_count: int
    indexed_count: int
    failed_count: int
    chunk_count: int = 0
    topic_count: int = 0
    embedding_model: str | None = None
    last_indexed_at: datetime | None = None
    failed_documents: tuple[FailedDocument, ...] = field(default=())

    @property
    def is_ready(self) -> bool:
        """At least one document is indexed and none is pending or failed."""
        return self.indexed_count > 0 and self.pending_count == 0 and self.failed_count == 0


class CollectionReads:
    def __init__(
        self,
        database: Database,
        namespaces: NamespaceService | None = None,
        *,
        topics: TopicLister | None = None,
    ) -> None:
        self._database = database
        self._namespaces = namespaces or NamespaceService()
        self._topics = topics or TopicLister()
        self._collections = CollectionRepo()
        self._documents = DocumentRepo()
        self._status = CollectionStatusRepo()

    async def collection_status(
        self, client_app_id: uuid.UUID, namespace_key: str, collection_key: str
    ) -> CollectionStatusRead:
        async with namespace_scope(
            self._database, self._namespaces, client_app_id, namespace_key
        ) as (session, namespace_id):
            collection = await self._require(session, namespace_id, collection_key)
            counts = await self._documents.count_by_status(session, namespace_id, collection.id)
            served = await self._status.served_chunk_stats(session, namespace_id, collection.id)
            failed = await self._status.list_failed(
                session, namespace_id, collection.id, limit=MAX_FAILED_DOCUMENTS
            )
            topic_count = await self._topics.count_topics(session, namespace_id, collection.id)
        return CollectionStatusRead(
            document_count=sum(counts.values()),
            pending_count=counts.get(DocumentStatus.PENDING, 0),
            indexed_count=counts.get(DocumentStatus.INDEXED, 0),
            failed_count=counts.get(DocumentStatus.FAILED, 0),
            chunk_count=served.chunk_count,
            topic_count=topic_count,
            embedding_model=served.embedding_model,
            last_indexed_at=served.last_indexed_at,
            failed_documents=tuple(failed),
        )

    async def list_topics(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        collection_key: str,
        *,
        cursor: str | None = None,
        limit: int = DEFAULT_PAGE_SIZE,
    ) -> TopicPage:
        async with namespace_scope(
            self._database, self._namespaces, client_app_id, namespace_key
        ) as (session, namespace_id):
            collection = await self._require(session, namespace_id, collection_key)
            return await self._topics.list_topics(
                session, namespace_id, collection.id, cursor=cursor, limit=limit
            )

    async def _require(
        self, session: AsyncSession, namespace_id: uuid.UUID, collection_key: str
    ) -> Collection:
        collection = await self._collections.get_by_key(session, namespace_id, collection_key)
        if collection is None:
            raise CollectionNotFound
        return collection
