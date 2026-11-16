"""Ports of the topic service (``TopicRepo`` implements ``TopicStore``; the ``embedder`` role
behind ``core/llm`` satisfies ``TopicEmbedder``)."""

import uuid
from collections.abc import Sequence
from typing import Protocol

from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.llm.schemas import Embeddings
from qumind.core.llm.usage import UsageRecorder
from qumind.core.topics.models import Topic
from qumind.core.topics.schemas import ResolvedTopicRow, TopicMatch


class TopicEmbedder(Protocol):
    async def embed(self, texts: Sequence[str], *, recorder: UsageRecorder) -> Embeddings: ...


class TopicStore(Protocol):
    """The ``TopicRepo`` surface the service uses (see ``repo.py`` for semantics)."""

    async def acquire_merge_lock(
        self, session: AsyncSession, namespace_id: uuid.UUID, collection_id: uuid.UUID
    ) -> None: ...

    async def get(
        self, session: AsyncSession, namespace_id: uuid.UUID, topic_id: uuid.UUID
    ) -> Topic | None: ...

    async def find_within_distance(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        *,
        collection_id: uuid.UUID,
        embedding_model: str,
        embedding: Sequence[float],
        max_distance: float,
    ) -> list[TopicMatch]: ...

    async def within_distance_of_topic(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        topic_id: uuid.UUID,
        *,
        among: Sequence[uuid.UUID],
        max_distance: float,
    ) -> list[uuid.UUID]: ...

    async def insert(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        *,
        collection_id: uuid.UUID,
        label: str,
        description: str,
        embedding: Sequence[float],
        embedding_model: str,
    ) -> uuid.UUID: ...

    async def link_chunks(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        topic_id: uuid.UUID,
        chunk_ids: Sequence[uuid.UUID],
    ) -> int: ...

    async def chunk_ids_for_topic(
        self, session: AsyncSession, namespace_id: uuid.UUID, topic_id: uuid.UUID
    ) -> list[uuid.UUID]: ...

    async def topic_ids_for_document(
        self, session: AsyncSession, namespace_id: uuid.UUID, document_id: uuid.UUID
    ) -> list[uuid.UUID]: ...

    async def delete_document_links(
        self, session: AsyncSession, namespace_id: uuid.UUID, document_id: uuid.UUID
    ) -> int: ...

    async def refresh_document_counts(
        self, session: AsyncSession, namespace_id: uuid.UUID, topic_ids: Sequence[uuid.UUID]
    ) -> int: ...

    async def repoint_aliases(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        *,
        from_topic_id: uuid.UUID,
        to_topic_id: uuid.UUID,
    ) -> int: ...

    async def insert_alias(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        *,
        old_topic_id: uuid.UUID,
        canonical_topic_id: uuid.UUID,
    ) -> None: ...

    async def delete(
        self, session: AsyncSession, namespace_id: uuid.UUID, topic_id: uuid.UUID
    ) -> bool: ...

    async def resolve(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        topic_ids: Sequence[uuid.UUID],
        *,
        collection_ids: Sequence[uuid.UUID],
    ) -> list[ResolvedTopicRow]: ...
