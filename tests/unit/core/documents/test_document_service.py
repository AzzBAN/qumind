import uuid
from datetime import UTC, datetime, timedelta
from typing import cast

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.documents.errors import CollectionNotFound, DocumentNotFound, DocumentTooLarge
from qumind.core.documents.hashing import hash_text
from qumind.core.documents.models import Document, DocumentStatus
from qumind.core.documents.schemas import (
    CollectionUpsert,
    DocumentOutcome,
    DocumentUpsert,
    DocumentUpsertResult,
    PathSegment,
)
from qumind.core.documents.service import DocumentService
from qumind.core.documents.storage import storage_prefix
from qumind.core.errors import PayloadTooLargeError
from tests.unit.core.documents.fake_stores import FakeCollections, FakeDeletions, FakeDocuments

NS = uuid.uuid4()
APP = uuid.uuid4()
SESSION = cast(AsyncSession, object())  # fakes never touch the session
T0 = datetime(2026, 1, 1, tzinfo=UTC)
MAX_BYTES = 100


class Harness:
    def __init__(self) -> None:
        self.collections = FakeCollections()
        self.documents = FakeDocuments()
        self.deletions = FakeDeletions()
        self.fenced: list[uuid.UUID] = []
        self.service = DocumentService(
            max_document_bytes=MAX_BYTES,
            collections=self.collections,
            documents=self.documents,
            deletions=self.deletions,
            fence=self._fence,
        )

    async def _fence(self, session: AsyncSession, namespace_id: uuid.UUID) -> None:
        self.fenced.append(namespace_id)

    async def put(
        self, content: str | None = "hello", key: str = "d", **kw: object
    ) -> DocumentUpsertResult:
        await self.service.upsert_collection(SESSION, NS, "c", CollectionUpsert())
        return await self.service.upsert_document(
            SESSION, NS, "c", key, DocumentUpsert.model_validate({"content": content, **kw})
        )

    def only_doc(self) -> Document:
        return next(iter(self.documents.rows.values()))


@pytest.fixture
def h() -> Harness:
    return Harness()


def mark_indexed(h: Harness) -> None:
    doc = h.only_doc()
    doc.indexed_content_hash = doc.content_hash
    doc.status = DocumentStatus.INDEXED.value


async def test_first_put_creates_pending_document_and_requests_indexing(h: Harness) -> None:
    result = await h.put("hello")

    assert result.outcome is DocumentOutcome.CREATED
    assert result.should_index is True
    assert result.status is DocumentStatus.PENDING
    assert h.only_doc().content_hash == hash_text("hello")


async def test_create_without_content_stays_pending_and_is_not_indexed(h: Harness) -> None:
    result = await h.put(None)

    assert result.outcome is DocumentOutcome.CREATED
    assert result.should_index is False
    assert h.only_doc().content_hash is None


async def test_unchanged_content_hash_on_indexed_document_is_noop(h: Harness) -> None:
    await h.put("hello")
    mark_indexed(h)
    before = h.only_doc().updated_at

    result = await h.put("hello")

    assert result.outcome is DocumentOutcome.UNCHANGED
    assert result.should_index is False
    assert h.only_doc().status == DocumentStatus.INDEXED
    assert h.only_doc().updated_at == before


async def test_metadata_change_does_not_request_reindex(h: Harness) -> None:
    await h.put("hello")
    mark_indexed(h)

    result = await h.put(
        None, path=[{"key": "u1", "title": "Unit", "sort_order": 1}], metadata={"a": 1}
    )

    assert result.outcome is DocumentOutcome.METADATA_CHANGED
    assert result.should_index is False
    assert h.only_doc().status == DocumentStatus.INDEXED
    assert h.only_doc().path == [PathSegment(key="u1", title="Unit", sort_order=1).model_dump()]
    assert h.only_doc().metadata_ == {"a": 1}


async def test_content_change_resets_to_pending_and_requests_indexing(h: Harness) -> None:
    await h.put("hello")
    mark_indexed(h)
    h.only_doc().index_error = {"code": "old"}

    result = await h.put("changed")

    assert result.outcome is DocumentOutcome.CONTENT_CHANGED
    assert result.should_index is True
    assert h.only_doc().status == DocumentStatus.PENDING
    assert h.only_doc().index_error is None
    assert h.only_doc().indexed_content_hash == hash_text("hello")


@pytest.mark.parametrize("content", ["hello", None])
async def test_same_content_on_failed_document_returns_reindex_queued(
    h: Harness, content: str | None
) -> None:
    await h.put("hello")
    doc = h.only_doc()
    doc.status = DocumentStatus.FAILED.value
    doc.index_error = {"code": "too_many_chunks"}

    result = await h.put(content)

    assert result.outcome is DocumentOutcome.REINDEX_QUEUED
    assert result.should_index is True
    assert result.status is DocumentStatus.PENDING
    assert doc.index_error is None


async def test_same_content_while_hash_differs_from_indexed_returns_reindex_queued(
    h: Harness,
) -> None:
    await h.put("hello")
    doc = h.only_doc()
    doc.indexed_content_hash = hash_text("older")
    doc.status = DocumentStatus.INDEXED.value

    result = await h.put("hello")

    assert result.outcome is DocumentOutcome.REINDEX_QUEUED
    assert doc.status == DocumentStatus.PENDING


async def test_metadata_only_put_on_failed_document_requeues(h: Harness) -> None:
    await h.put("hello")
    h.only_doc().status = DocumentStatus.FAILED.value

    result = await h.put(None, title="New title")

    assert result.outcome is DocumentOutcome.REINDEX_QUEUED
    assert h.only_doc().title == "New title"


async def test_outcome_precedence(h: Harness) -> None:
    # content_changed beats reindex_queued and metadata_changed
    await h.put("hello")
    h.only_doc().status = DocumentStatus.FAILED.value
    changed = await h.put("other", title="t")
    assert changed.outcome is DocumentOutcome.CONTENT_CHANGED
    assert h.only_doc().title == "t"  # metadata applied whatever the outcome

    # reindex_queued beats metadata_changed
    h.only_doc().status = DocumentStatus.FAILED.value
    requeued = await h.put("other", title="t2")
    assert requeued.outcome is DocumentOutcome.REINDEX_QUEUED
    assert h.only_doc().title == "t2"

    # stale_ignored beats everything, and applies nothing
    h.only_doc().source_updated_at = T0
    h.only_doc().status = DocumentStatus.FAILED.value
    stale = await h.put("third", title="t3", source_updated_at=T0 - timedelta(days=1))
    assert stale.outcome is DocumentOutcome.STALE_IGNORED
    assert h.only_doc().title == "t2"
    assert h.only_doc().content_hash == hash_text("other")


async def test_stale_put_on_failed_document_is_ignored(h: Harness) -> None:
    await h.put("hello", source_updated_at=T0)
    doc = h.only_doc()
    doc.status = DocumentStatus.FAILED.value
    doc.index_error = {"code": "x"}

    result = await h.put("hello", source_updated_at=T0 - timedelta(seconds=1))

    assert result.outcome is DocumentOutcome.STALE_IGNORED
    assert result.should_index is False
    assert doc.status == DocumentStatus.FAILED
    assert doc.index_error == {"code": "x"}


async def test_older_source_updated_at_is_ignored(h: Harness) -> None:
    await h.put("hello", source_updated_at=T0)

    result = await h.put("newer content", source_updated_at=T0 - timedelta(hours=1))

    assert result.outcome is DocumentOutcome.STALE_IGNORED
    assert h.only_doc().content_hash == hash_text("hello")
    assert h.only_doc().source_updated_at == T0


async def test_equal_or_newer_source_updated_at_is_applied(h: Harness) -> None:
    await h.put("hello", source_updated_at=T0)

    equal = await h.put("v2", source_updated_at=T0)
    newer = await h.put("v3", source_updated_at=T0 + timedelta(hours=1))

    assert equal.outcome is DocumentOutcome.CONTENT_CHANGED
    assert newer.outcome is DocumentOutcome.CONTENT_CHANGED
    assert h.only_doc().source_updated_at == T0 + timedelta(hours=1)


async def test_oversized_document_rejected_with_413(h: Harness) -> None:
    with pytest.raises(DocumentTooLarge) as exc:
        await h.put("x" * (MAX_BYTES + 1))

    assert isinstance(exc.value, PayloadTooLargeError)
    assert exc.value.code == "document_too_large"
    assert h.documents.rows == {}


async def test_limit_counts_utf8_bytes_not_characters(h: Harness) -> None:
    with pytest.raises(DocumentTooLarge):
        await h.put("é" * (MAX_BYTES // 2 + 1))

    await h.put("é" * (MAX_BYTES // 2))  # exactly at the limit is accepted


async def test_document_in_missing_collection_is_not_found(h: Harness) -> None:
    with pytest.raises(CollectionNotFound):
        await h.service.upsert_document(SESSION, NS, "nope", "d", DocumentUpsert(content="x"))


async def test_writes_take_the_write_fence_first(h: Harness) -> None:
    await h.put("hello")
    await h.service.delete_document(SESSION, APP, NS, "c", "d")
    await h.service.delete_collection(SESSION, APP, NS, "c")

    assert h.fenced == [NS] * 4  # upsert collection, upsert document, 2 deletes


async def test_collection_upsert_keeps_unprovided_fields(h: Harness) -> None:
    await h.service.upsert_collection(
        SESSION, NS, "c", CollectionUpsert(title="T", metadata={"a": 1})
    )

    read = await h.service.upsert_collection(SESSION, NS, "c", CollectionUpsert(title="T2"))

    assert (read.title, read.metadata) == ("T2", {"a": 1})


async def test_delete_collection_hard_deletes_documents(h: Harness) -> None:
    await h.put("hello")
    collection_id = next(iter(h.collections.rows))

    deletion = await h.service.delete_collection(SESSION, APP, NS, "c")

    assert h.collections.rows == {}
    assert deletion.storage_prefix == storage_prefix(APP, NS, collection_id)
    assert len(h.deletions.rows) == 1


async def test_delete_document_writes_one_storage_deletion_for_document_prefix(
    h: Harness,
) -> None:
    await h.put("hello")
    doc = h.only_doc()

    deletion = await h.service.delete_document(SESSION, APP, NS, "c", "d")

    assert h.documents.rows == {}
    assert deletion.storage_prefix == storage_prefix(APP, NS, doc.collection_id, doc.id)
    assert len(h.deletions.rows) == 1


async def test_delete_missing_document_writes_no_outbox_row(h: Harness) -> None:
    await h.put("hello")

    with pytest.raises(DocumentNotFound):
        await h.service.delete_document(SESSION, APP, NS, "c", "missing")

    assert h.deletions.rows == []


async def test_other_namespace_cannot_see_document(h: Harness) -> None:
    await h.put("hello")

    with pytest.raises(CollectionNotFound):
        await h.service.get_document(SESSION, uuid.uuid4(), "c", "d")
