"""Topic listing cursor and paging logic with an in-memory store (plan P1-34)."""

import uuid
from datetime import UTC, datetime, timedelta
from typing import cast

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.topics.listing import (
    InvalidCursor,
    TopicLister,
    TopicSummary,
    decode_cursor,
    encode_cursor,
)

NS = uuid.uuid4()
COLLECTION = uuid.uuid4()
SESSION = cast(AsyncSession, object())  # the fake store never touches the session
T0 = datetime(2026, 11, 17, tzinfo=UTC)


def topic(n: int) -> TopicSummary:
    return TopicSummary(uuid.UUID(int=n), f"T{n}", "d", 1, T0 + timedelta(seconds=n))


class FakeStore:
    def __init__(self, rows: list[TopicSummary]) -> None:
        self.rows = rows
        self.limits: list[int] = []

    async def list_visible(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        collection_id: uuid.UUID,
        *,
        after: tuple[datetime, uuid.UUID] | None,
        limit: int,
    ) -> list[TopicSummary]:
        self.limits.append(limit)
        rest = [r for r in self.rows if after is None or (r.created_at, r.id) > after]
        return rest[:limit]

    async def count_visible(
        self, session: AsyncSession, namespace_id: uuid.UUID, collection_id: uuid.UUID
    ) -> int:
        return len(self.rows)


def test_cursor_round_trips_position() -> None:
    original = topic(7)

    position = decode_cursor(encode_cursor(original))

    assert (position.created_at, position.topic_id) == (original.created_at, original.id)


@pytest.mark.parametrize(
    "cursor",
    ["", "!!!", "AAAA", "bm90LWEtY3Vyc29y", "MjAyNi0xMS0xN3x4"],
)
def test_garbage_cursor_is_rejected(cursor: str) -> None:
    with pytest.raises(InvalidCursor):
        decode_cursor(cursor)


def test_cursor_without_timezone_is_rejected() -> None:
    naive = TopicSummary(uuid.UUID(int=1), "x", "d", 1, datetime(2026, 1, 1))
    with pytest.raises(InvalidCursor):
        decode_cursor(encode_cursor(naive))


async def test_pages_cover_every_topic_once_and_last_page_has_no_cursor() -> None:
    store = FakeStore([topic(n) for n in range(1, 6)])
    lister = TopicLister(store)

    first = await lister.list_topics(SESSION, NS, COLLECTION, limit=2)
    second = await lister.list_topics(SESSION, NS, COLLECTION, cursor=first.next_cursor, limit=2)
    third = await lister.list_topics(SESSION, NS, COLLECTION, cursor=second.next_cursor, limit=2)

    assert [[t.label for t in p.items] for p in (first, second, third)] == [
        ["T1", "T2"],
        ["T3", "T4"],
        ["T5"],
    ]
    assert (first.next_cursor is None, second.next_cursor is None, third.next_cursor) == (
        False,
        False,
        None,
    )


async def test_exactly_full_last_page_has_no_cursor_and_fetches_one_extra_row() -> None:
    store = FakeStore([topic(1), topic(2)])

    page = await TopicLister(store).list_topics(SESSION, NS, COLLECTION, limit=2)

    assert page.next_cursor is None
    assert store.limits == [3]


@pytest.mark.parametrize("limit", [0, -1, 101])
async def test_limit_out_of_range_is_rejected(limit: int) -> None:
    with pytest.raises(ValueError, match="limit"):
        await TopicLister(FakeStore([])).list_topics(SESSION, NS, COLLECTION, limit=limit)


async def test_count_topics_delegates_to_the_store() -> None:
    lister = TopicLister(FakeStore([topic(1), topic(2)]))

    count = await lister.count_topics(SESSION, NS, COLLECTION)

    assert count == 2
