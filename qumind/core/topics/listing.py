"""Topic listing for clients (spec §6.4 rule 9, plan P1-34): canonical topics of one collection,
cursor-paginated, hiding topics no document links any more (A12).

Merged-away topics are deleted rows, so they never appear; clients holding their IDs resolve
them through ``TopicService.resolve_topic_ids``. Order is ``(created_at, id)``, a total order
(topics made in one transaction share ``created_at`` and fall back to ``id``), so a page never
repeats or skips a topic that existed when the listing began.
The cursor is opaque to clients: base64url of ``<created_at isoformat>|<topic id>``.
"""

import base64
import binascii
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Final, Protocol

from sqlalchemy import func, select, tuple_
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.errors import InvalidInputError
from qumind.core.topics.models import Topic

__all__ = [
    "DEFAULT_PAGE_SIZE",
    "MAX_PAGE_SIZE",
    "InvalidCursor",
    "TopicListRepo",
    "TopicListStore",
    "TopicLister",
    "TopicPage",
    "TopicSummary",
]

MAX_PAGE_SIZE: Final = 100
DEFAULT_PAGE_SIZE: Final = 50
_SEPARATOR: Final = "|"


class InvalidCursor(InvalidInputError):  # noqa: N818  # name mirrors its stable code
    code = "invalid_cursor"
    default_message = "The cursor is not valid"


@dataclass(frozen=True, slots=True)
class TopicSummary:
    id: uuid.UUID
    label: str
    description: str
    document_count: int
    created_at: datetime


@dataclass(frozen=True, slots=True)
class TopicPage:
    items: tuple[TopicSummary, ...]
    next_cursor: str | None


@dataclass(frozen=True, slots=True)
class _Position:
    created_at: datetime
    topic_id: uuid.UUID


def encode_cursor(topic: TopicSummary) -> str:
    raw = f"{topic.created_at.isoformat()}{_SEPARATOR}{topic.id}"
    return base64.urlsafe_b64encode(raw.encode()).decode().rstrip("=")


def decode_cursor(cursor: str) -> _Position:
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        created, topic_id = base64.urlsafe_b64decode(padded.encode()).decode().split(_SEPARATOR)
        position = _Position(datetime.fromisoformat(created), uuid.UUID(topic_id))
    except (ValueError, binascii.Error) as error:
        raise InvalidCursor from error
    if position.created_at.tzinfo is None:
        raise InvalidCursor
    return position


class TopicListStore(Protocol):
    async def list_visible(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        collection_id: uuid.UUID,
        *,
        after: tuple[datetime, uuid.UUID] | None,
        limit: int,
    ) -> list[TopicSummary]: ...

    async def count_visible(
        self, session: AsyncSession, namespace_id: uuid.UUID, collection_id: uuid.UUID
    ) -> int: ...


class TopicListRepo:
    async def list_visible(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        collection_id: uuid.UUID,
        *,
        after: tuple[datetime, uuid.UUID] | None,
        limit: int,
    ) -> list[TopicSummary]:
        """Topics with ``document_count > 0`` after the position, oldest first."""
        stmt = (
            select(Topic.id, Topic.label, Topic.description, Topic.document_count, Topic.created_at)
            .where(
                Topic.namespace_id == namespace_id,
                Topic.collection_id == collection_id,
                Topic.document_count > 0,
            )
            .order_by(Topic.created_at, Topic.id)
            .limit(limit)
        )
        if after is not None:
            stmt = stmt.where(tuple_(Topic.created_at, Topic.id) > tuple_(*after))
        return [
            TopicSummary(row.id, row.label, row.description, row.document_count, row.created_at)
            for row in await session.execute(stmt)
        ]

    async def count_visible(
        self, session: AsyncSession, namespace_id: uuid.UUID, collection_id: uuid.UUID
    ) -> int:
        """Topics of the collection with ``document_count > 0`` (what the listing shows)."""
        stmt = (
            select(func.count())
            .select_from(Topic)
            .where(
                Topic.namespace_id == namespace_id,
                Topic.collection_id == collection_id,
                Topic.document_count > 0,
            )
        )
        return (await session.execute(stmt)).scalar_one()


class TopicLister:
    def __init__(self, repo: TopicListStore | None = None) -> None:
        self._repo: TopicListStore = repo or TopicListRepo()

    async def list_topics(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        collection_id: uuid.UUID,
        *,
        cursor: str | None = None,
        limit: int = DEFAULT_PAGE_SIZE,
    ) -> TopicPage:
        """One page; ``next_cursor`` is ``None`` on the last page. ``limit`` is 1 to 100."""
        if not 1 <= limit <= MAX_PAGE_SIZE:
            msg = f"limit must be between 1 and {MAX_PAGE_SIZE}, got {limit}"
            raise ValueError(msg)
        position = decode_cursor(cursor) if cursor is not None else None
        rows = await self._repo.list_visible(
            session,
            namespace_id,
            collection_id,
            after=(position.created_at, position.topic_id) if position else None,
            limit=limit + 1,
        )
        page = tuple(rows[:limit])
        has_more = len(rows) > limit
        return TopicPage(items=page, next_cursor=encode_cursor(page[-1]) if has_more else None)

    async def count_topics(
        self, session: AsyncSession, namespace_id: uuid.UUID, collection_id: uuid.UUID
    ) -> int:
        return await self._repo.count_visible(session, namespace_id, collection_id)
