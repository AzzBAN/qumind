"""D18 stored-file cleanup step: delete the prefix, then the outbox row; retry on failure."""

import uuid
from datetime import UTC, datetime, timedelta
from typing import cast

from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.documents.models import StorageDeletion
from qumind.core.documents.service import (
    CLEANUP_RETRY_BASE_S,
    CLEANUP_RETRY_MAX_S,
    CleanupOutcome,
    DocumentService,
)
from tests.unit.core.documents.fake_stores import FakeDeletions, FakeFileStore, FakeTopicDetacher

NS = uuid.uuid4()
OTHER_NS = uuid.uuid4()
SESSION = cast(AsyncSession, object())
NOW = datetime(2026, 3, 1, tzinfo=UTC)
PREFIX = f"{uuid.uuid4()}/{NS}/{uuid.uuid4()}/{uuid.uuid4()}"


class FailingStore(FakeFileStore):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    async def delete_prefix(self, prefix: str) -> None:
        raise self.error


class Env:
    def __init__(self, store: FakeFileStore | None = None) -> None:
        self.store = store or FakeFileStore()
        self.deletions = FakeDeletions()
        self.service = DocumentService(
            topics=FakeTopicDetacher(),
            max_document_bytes=10,
            max_file_bytes=10,
            file_store=self.store,
            deletions=self.deletions,
            clock=lambda: NOW,
        )

    async def outbox(self, prefix: str = PREFIX, ns: uuid.UUID = NS) -> StorageDeletion:
        return await self.deletions.insert(SESSION, ns, prefix)

    async def run(self, row: StorageDeletion, ns: uuid.UUID = NS) -> CleanupOutcome:
        return await self.service.delete_stored_files(SESSION, ns, row.id)


async def test_file_cleanup_deletes_prefix_then_outbox_row() -> None:
    env = Env()
    env.store.objects = {f"{PREFIX}/a": b"1", f"{PREFIX}/b": b"2", "other/x": b"3"}
    row = await env.outbox()

    outcome = await env.run(row)

    assert outcome is CleanupOutcome.DELETED
    assert env.store.objects == {"other/x": b"3"}
    assert env.deletions.rows == []


async def test_file_cleanup_is_idempotent() -> None:
    env = Env()
    env.store.objects = {f"{PREFIX}/a": b"1"}
    row = await env.outbox()
    await env.run(row)

    again = await env.run(row)

    assert again is CleanupOutcome.ALREADY_DONE
    assert env.store.objects == {}


async def test_file_cleanup_with_nothing_stored_still_removes_row() -> None:
    env = Env()
    row = await env.outbox()

    outcome = await env.run(row)

    assert outcome is CleanupOutcome.DELETED
    assert env.deletions.rows == []


async def test_file_cleanup_failure_keeps_outbox_row_for_retry() -> None:
    env = Env(FailingStore(OSError("disk on fire at /secret/path")))
    row = await env.outbox()

    outcome = await env.run(row)

    assert outcome is CleanupOutcome.RETRY_LATER
    (kept,) = env.deletions.rows
    assert kept.attempts == 1
    assert kept.next_attempt_at == NOW + timedelta(seconds=CLEANUP_RETRY_BASE_S)
    assert kept.last_error == "OSError"  # type only: no paths or messages


async def test_file_cleanup_backoff_grows_and_is_capped() -> None:
    env = Env(FailingStore(OSError("x")))
    row = await env.outbox()

    delays = []
    for _ in range(30):
        await env.run(row)
        delays.append((row.next_attempt_at - NOW).total_seconds())

    assert delays[0] == CLEANUP_RETRY_BASE_S
    assert delays[1] == CLEANUP_RETRY_BASE_S * 2
    assert max(delays) == CLEANUP_RETRY_MAX_S
    assert row.attempts == 30


async def test_file_cleanup_retry_succeeds_after_a_failure() -> None:
    env = Env(FailingStore(OSError("x")))
    row = await env.outbox()
    await env.run(row)
    env.service = DocumentService(
        topics=FakeTopicDetacher(),
        max_document_bytes=10,
        max_file_bytes=10,
        file_store=FakeFileStore(),
        deletions=env.deletions,
        clock=lambda: NOW,
    )

    outcome = await env.run(row)

    assert outcome is CleanupOutcome.DELETED
    assert env.deletions.rows == []


async def test_file_cleanup_for_other_namespace_touches_nothing() -> None:
    env = Env()
    env.store.objects = {f"{PREFIX}/a": b"1"}
    row = await env.outbox()

    outcome = await env.run(row, ns=OTHER_NS)

    assert outcome is CleanupOutcome.ALREADY_DONE
    assert env.store.objects == {f"{PREFIX}/a": b"1"}
    assert env.deletions.rows == [row]


async def test_file_cleanup_does_not_delete_sibling_prefixes() -> None:
    env = Env()
    env.store.objects = {f"{PREFIX}/a": b"1", f"{PREFIX}2/a": b"2"}
    row = await env.outbox()

    await env.run(row)

    assert env.store.objects == {f"{PREFIX}2/a": b"2"}
