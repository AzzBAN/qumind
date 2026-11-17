import uuid
from datetime import UTC, datetime, timedelta
from typing import cast

import pytest
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.config import FetchSettings
from qumind.core.documents.deletion import DocumentDeletion
from qumind.core.documents.errors import (
    CollectionNotFound,
    DocumentNotFound,
    DocumentTooLarge,
    EmptyFile,
    FileTooLarge,
)
from qumind.core.documents.hashing import hash_bytes, hash_text
from qumind.core.documents.models import (
    Document,
    DocumentFile,
    DocumentFileOrigin,
    DocumentFileStatus,
    DocumentStatus,
)
from qumind.core.documents.schemas import (
    CollectionUpsert,
    DocumentOutcome,
    DocumentUpsert,
    DocumentUpsertResult,
    IndexFollowUp,
    PathSegment,
)
from qumind.core.documents.service import DocumentService
from qumind.core.documents.storage import storage_prefix
from qumind.core.errors import PayloadTooLargeError
from qumind.core.net import AddressPolicy
from tests.unit.core.documents.fake_stores import (
    FakeCollections,
    FakeDeletions,
    FakeDocuments,
    FakeFiles,
    FakeFileStore,
    FakeTopicDetacher,
)

NS = uuid.uuid4()
APP = uuid.uuid4()
SESSION = cast(AsyncSession, object())  # fakes never touch the session
T0 = datetime(2026, 1, 1, tzinfo=UTC)
MAX_BYTES = 100
MAX_FILE_BYTES = 400


class Harness:
    def __init__(self) -> None:
        self.events: list[str] = []
        self.collections = FakeCollections()
        self.documents = FakeDocuments(self.events)
        self.deletions = FakeDeletions()
        self.topics = FakeTopicDetacher(self.events)
        self.fenced: list[uuid.UUID] = []
        self.files = FakeFiles(self.events)
        self.store = FakeFileStore(self.events)
        self.service = DocumentService(
            max_document_bytes=MAX_BYTES,
            max_file_bytes=MAX_FILE_BYTES,
            collections=self.collections,
            documents=self.documents,
            files=self.files,
            file_store=self.store,
            fetch_policy=AddressPolicy.from_settings(FetchSettings()),
            fence=self._fence,
        )
        self.deletion = DocumentDeletion(
            file_store=self.store,
            topics=self.topics,
            collections=self.collections,
            documents=self.documents,
            deletions=self.deletions,
            fence=self._fence,
        )

    async def _fence(self, session: AsyncSession, namespace_id: uuid.UUID) -> None:
        self.events.append("fence")
        self.fenced.append(namespace_id)

    async def put(
        self, content: str | None = "hello", key: str = "d", **kw: object
    ) -> DocumentUpsertResult:
        await self.service.upsert_collection(SESSION, NS, "c", CollectionUpsert())
        body = dict(kw) if content is None else {"content": content, **kw}
        return await self.service.upsert_document(
            SESSION, APP, NS, "c", key, DocumentUpsert.model_validate(body)
        )

    async def attach(
        self, data: bytes = b"%PDF-1.7 body", mime_type: str = "application/pdf", key: str = "d"
    ) -> DocumentUpsertResult:
        return await self.service.attach_file(
            SESSION, APP, NS, "c", key, data=data, mime_type=mime_type
        )

    def current_files(self) -> list[DocumentFile]:
        return [f for f in self.files.rows if f.superseded_at is None]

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
    assert isinstance(result.follow_up, IndexFollowUp)
    assert result.status is DocumentStatus.PENDING
    assert h.only_doc().content_hash == hash_text("hello")


async def test_create_without_content_stays_pending_and_is_not_indexed(h: Harness) -> None:
    result = await h.put(None)

    assert result.outcome is DocumentOutcome.CREATED
    assert result.follow_up is None
    assert h.only_doc().content_hash is None


async def test_unchanged_content_hash_on_indexed_document_is_noop(h: Harness) -> None:
    await h.put("hello")
    mark_indexed(h)
    before = h.only_doc().updated_at

    result = await h.put("hello")

    assert result.outcome is DocumentOutcome.UNCHANGED
    assert result.follow_up is None
    assert h.only_doc().status == DocumentStatus.INDEXED
    assert h.only_doc().updated_at == before


async def test_metadata_change_does_not_request_reindex(h: Harness) -> None:
    await h.put("hello")
    mark_indexed(h)

    result = await h.put(
        None, path=[{"key": "u1", "title": "Unit", "sort_order": 1}], metadata={"a": 1}
    )

    assert result.outcome is DocumentOutcome.METADATA_CHANGED
    assert result.follow_up is None
    assert h.only_doc().status == DocumentStatus.INDEXED
    assert h.only_doc().path == [PathSegment(key="u1", title="Unit", sort_order=1).model_dump()]
    assert h.only_doc().metadata_ == {"a": 1}


async def test_content_change_resets_to_pending_and_requests_indexing(h: Harness) -> None:
    await h.put("hello")
    mark_indexed(h)
    h.only_doc().index_error = {"code": "old"}

    result = await h.put("changed")

    assert result.outcome is DocumentOutcome.CONTENT_CHANGED
    assert isinstance(result.follow_up, IndexFollowUp)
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
    assert isinstance(result.follow_up, IndexFollowUp)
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
    assert result.follow_up is None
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
        await h.service.upsert_document(SESSION, APP, NS, "nope", "d", DocumentUpsert(content="x"))


async def test_writes_take_the_write_fence_first(h: Harness) -> None:
    await h.put("hello")
    await h.deletion.delete_document(SESSION, APP, NS, "c", "d")
    await h.deletion.delete_collection(SESSION, APP, NS, "c")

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

    deletion = await h.deletion.delete_collection(SESSION, APP, NS, "c")

    assert h.collections.rows == {}
    assert deletion.storage_prefix == storage_prefix(APP, NS, collection_id)
    assert len(h.deletions.rows) == 1


async def test_delete_document_writes_one_storage_deletion_for_document_prefix(
    h: Harness,
) -> None:
    await h.put("hello")
    doc = h.only_doc()

    deletion = await h.deletion.delete_document(SESSION, APP, NS, "c", "d")

    assert h.documents.rows == {}
    assert deletion.storage_prefix == storage_prefix(APP, NS, doc.collection_id, doc.id)
    assert len(h.deletions.rows) == 1


async def test_delete_document_detaches_topics_after_document_lock_before_delete(
    h: Harness,
) -> None:
    await h.put("hello")
    doc = h.only_doc()
    h.events.clear()

    await h.deletion.delete_document(SESSION, APP, NS, "c", "d")

    assert h.topics.calls == [(doc.collection_id, doc.id)]
    assert h.events == ["fence", "document_lock", "detach_topics"]


async def test_delete_missing_document_detaches_nothing(h: Harness) -> None:
    await h.put("hello")

    with pytest.raises(DocumentNotFound):
        await h.deletion.delete_document(SESSION, APP, NS, "c", "missing")

    assert h.topics.calls == []


async def test_delete_missing_document_writes_no_outbox_row(h: Harness) -> None:
    await h.put("hello")

    with pytest.raises(DocumentNotFound):
        await h.deletion.delete_document(SESSION, APP, NS, "c", "missing")

    assert h.deletions.rows == []


async def test_other_namespace_cannot_see_document(h: Harness) -> None:
    await h.put("hello")

    with pytest.raises(CollectionNotFound):
        await h.service.get_document(SESSION, uuid.uuid4(), "c", "d")


async def test_put_with_new_content_stores_inline_source_as_current(h: Harness) -> None:
    await h.put("hello")

    (current,) = h.current_files()
    doc = h.only_doc()
    assert current.origin == DocumentFileOrigin.INLINE
    assert current.status == DocumentFileStatus.STORED
    assert current.mime_type == "text/markdown"
    assert current.size_bytes == len(b"hello")
    assert current.content_hash == hash_text("hello")
    assert h.store.objects == {current.storage_key: b"hello"}
    prefix = storage_prefix(APP, NS, doc.collection_id, doc.id)
    assert current.storage_key.startswith(prefix + "/")


async def test_put_with_changed_content_supersedes_previous_source_and_keeps_it(
    h: Harness,
) -> None:
    await h.put("hello")
    first = h.current_files()[0]

    await h.put("changed")

    (current,) = h.current_files()
    assert current.id != first.id
    assert first.superseded_at is not None
    assert len(h.files.rows) == 2
    assert h.store.objects[first.storage_key] == b"hello"  # replaced files are kept (D21)
    assert h.store.objects[current.storage_key] == b"changed"


async def test_unchanged_content_writes_no_object(h: Harness) -> None:
    await h.put("hello")
    mark_indexed(h)
    h.events.clear()

    result = await h.put("hello")

    assert result.outcome is DocumentOutcome.UNCHANGED
    assert "put" not in h.events
    assert len(h.store.objects) == 1
    assert len(h.files.rows) == 1


async def test_stale_put_writes_no_object(h: Harness) -> None:
    await h.put("hello", source_updated_at=T0)

    result = await h.put("other", source_updated_at=T0 - timedelta(days=1))

    assert result.outcome is DocumentOutcome.STALE_IGNORED
    assert len(h.store.objects) == 1
    assert h.current_files()[0].content_hash == hash_text("hello")


async def test_metadata_only_put_keeps_current_source(h: Harness) -> None:
    await h.put("hello")
    mark_indexed(h)
    first = h.current_files()[0]

    result = await h.put(None, metadata={"a": 1})

    assert result.outcome is DocumentOutcome.METADATA_CHANGED
    assert h.current_files() == [first]
    assert len(h.store.objects) == 1


async def test_reindex_queued_writes_no_object(h: Harness) -> None:
    await h.put("hello")
    h.only_doc().status = DocumentStatus.FAILED.value

    result = await h.put("hello")

    assert result.outcome is DocumentOutcome.REINDEX_QUEUED
    assert len(h.store.objects) == 1
    assert len(h.files.rows) == 1


async def test_create_without_content_writes_no_object(h: Harness) -> None:
    await h.put(None)

    assert h.store.objects == {}
    assert h.files.rows == []


async def test_content_added_to_contentless_document_stores_source(h: Harness) -> None:
    await h.put(None)

    result = await h.put("hello")

    assert result.outcome is DocumentOutcome.CONTENT_CHANGED
    assert len(h.current_files()) == 1


async def test_document_content_hash_matches_current_source_hash(h: Harness) -> None:
    await h.put("hello")
    await h.put("changed")

    assert h.only_doc().content_hash == h.current_files()[0].content_hash == hash_text("changed")


async def test_failed_object_write_rolls_back_rows(h: Harness) -> None:
    h.store.fail_on_put = True

    with pytest.raises(OSError, match="disk full"):
        await h.put("hello")

    assert h.files.rows == []  # no file row is ever inserted before the object exists
    assert h.store.objects == {}


async def test_object_written_before_failed_commit_is_unreferenced(h: Harness) -> None:
    await h.put("hello")
    doc = h.only_doc()

    # A caller whose commit fails drops its rows; the object stays under the document prefix.
    h.files.rows.clear()
    (key,) = h.store.objects
    assert key.startswith(storage_prefix(APP, NS, doc.collection_id, doc.id) + "/")
    await h.store.delete_prefix(storage_prefix(APP, NS, doc.collection_id, doc.id))
    assert h.store.objects == {}


async def test_inline_object_written_after_write_fence_acquired(h: Harness) -> None:
    await h.put("hello")

    assert h.events.index("fence") < h.events.index("put")
    assert h.events.index("put") < h.events.index("insert_file")


async def test_supersede_runs_between_object_write_and_new_row_on_change(h: Harness) -> None:
    await h.put("hello")
    h.events.clear()

    await h.put("changed")

    assert h.events == ["fence", "fence", "put", "supersede", "insert_file"]


async def test_explicit_null_title_clears_title(h: Harness) -> None:
    await h.put("hello", title="T")
    mark_indexed(h)

    result = await h.put(None, title=None)

    assert result.outcome is DocumentOutcome.METADATA_CHANGED
    assert h.only_doc().title is None


async def test_explicit_null_title_on_untitled_document_is_unchanged(h: Harness) -> None:
    await h.put("hello")
    mark_indexed(h)

    result = await h.put(None, title=None)

    assert result.outcome is DocumentOutcome.UNCHANGED


async def test_omitted_title_leaves_title_unchanged(h: Harness) -> None:
    await h.put("hello", title="T")

    await h.put(None, metadata={"a": 1})

    assert h.only_doc().title == "T"


@pytest.mark.parametrize("field", ["content", "path", "metadata"])
def test_explicit_null_path_or_metadata_or_content_is_rejected(field: str) -> None:
    with pytest.raises(ValidationError):
        DocumentUpsert.model_validate({field: None})


def test_explicit_null_collection_metadata_is_rejected() -> None:
    with pytest.raises(ValidationError):
        CollectionUpsert.model_validate({"metadata": None})


async def test_collection_explicit_null_title_clears_title(h: Harness) -> None:
    await h.service.upsert_collection(SESSION, NS, "c", CollectionUpsert(title="T"))

    read = await h.service.upsert_collection(
        SESSION, NS, "c", CollectionUpsert.model_validate({"title": None})
    )

    assert read.title is None


async def test_collection_omitted_title_leaves_title_unchanged(h: Harness) -> None:
    await h.service.upsert_collection(SESSION, NS, "c", CollectionUpsert(title="T"))

    read = await h.service.upsert_collection(SESSION, NS, "c", CollectionUpsert(metadata={"a": 1}))

    assert read.title == "T"


async def test_content_type_defaults_to_markdown(h: Harness) -> None:
    await h.put("hello")

    assert DocumentUpsert(content="x").content_type == "text/markdown"
    assert h.current_files()[0].mime_type == "text/markdown"


async def test_content_type_text_plain_is_stored_as_mime_type(h: Harness) -> None:
    await h.put("hello", content_type="text/plain")

    assert h.current_files()[0].mime_type == "text/plain"


def test_unsupported_content_type_is_rejected() -> None:
    with pytest.raises(ValidationError):
        DocumentUpsert.model_validate({"content": "x", "content_type": "application/pdf"})


async def test_content_type_change_alone_does_not_reindex_or_write(h: Harness) -> None:
    await h.put("hello")
    mark_indexed(h)

    result = await h.put("hello", content_type="text/plain")

    assert result.outcome is DocumentOutcome.UNCHANGED
    assert h.current_files()[0].mime_type == "text/markdown"


async def test_attach_file_stores_upload_as_current_source(h: Harness) -> None:
    await h.put(None)
    data = b"%PDF-1.7 body"

    result = await h.attach(data)

    (current,) = h.current_files()
    assert result.outcome is DocumentOutcome.CONTENT_CHANGED
    assert isinstance(result.follow_up, IndexFollowUp)
    assert result.content_hash == hash_bytes(data)
    assert h.only_doc().content_hash == hash_bytes(data)
    assert (current.origin, current.mime_type, current.size_bytes, current.status) == (
        DocumentFileOrigin.UPLOAD.value,
        "application/pdf",
        len(data),
        DocumentFileStatus.STORED.value,
    )
    assert h.store.objects == {current.storage_key: data}


async def test_attach_file_supersedes_inline_source_and_keeps_it(h: Harness) -> None:
    await h.put("hello")
    inline = h.current_files()[0]

    await h.attach(b"uploaded text", "text/plain")

    (current,) = h.current_files()
    assert current.origin == DocumentFileOrigin.UPLOAD.value
    assert inline.superseded_at is not None
    assert h.store.objects[inline.storage_key] == b"hello"
    assert h.only_doc().status == DocumentStatus.PENDING.value


async def test_inline_put_supersedes_uploaded_file_and_keeps_it(h: Harness) -> None:
    await h.put(None)
    await h.attach(b"uploaded text", "text/plain")
    uploaded = h.current_files()[0]

    await h.put("inline now")

    (current,) = h.current_files()
    assert current.origin == DocumentFileOrigin.INLINE.value
    assert uploaded.superseded_at is not None
    assert h.store.objects[uploaded.storage_key] == b"uploaded text"


async def test_replacing_file_keeps_previous_original(h: Harness) -> None:
    await h.put(None)
    await h.attach(b"first", "text/plain")
    first = h.current_files()[0]

    await h.attach(b"second", "text/plain")

    (current,) = h.current_files()
    assert current.id != first.id
    assert first.superseded_at is not None
    assert h.store.objects[first.storage_key] == b"first"
    assert h.store.objects[current.storage_key] == b"second"
    assert len(h.files.rows) == 2


async def test_upload_with_same_hash_as_current_writes_nothing(h: Harness) -> None:
    await h.put(None)
    await h.attach(b"same bytes", "text/plain")
    mark_indexed(h)
    h.events.clear()

    result = await h.attach(b"same bytes", "text/plain")

    assert result.outcome is DocumentOutcome.UNCHANGED
    assert result.follow_up is None
    assert "put" not in h.events
    assert len(h.store.objects) == 1
    assert len(h.files.rows) == 1


async def test_upload_with_same_hash_on_failed_document_returns_reindex_queued(
    h: Harness,
) -> None:
    await h.put(None)
    await h.attach(b"same bytes", "text/plain")
    h.only_doc().status = DocumentStatus.FAILED.value

    result = await h.attach(b"same bytes", "text/plain")

    assert result.outcome is DocumentOutcome.REINDEX_QUEUED
    assert isinstance(result.follow_up, IndexFollowUp)
    assert len(h.store.objects) == 1
    assert h.only_doc().status == DocumentStatus.PENDING.value


async def test_upload_with_same_hash_as_inline_content_is_unchanged(h: Harness) -> None:
    await h.put("hello")
    mark_indexed(h)

    result = await h.attach(b"hello", "text/plain")

    assert result.outcome is DocumentOutcome.UNCHANGED
    assert len(h.store.objects) == 1


async def test_upload_over_file_limit_is_rejected_and_writes_nothing(h: Harness) -> None:
    await h.put(None)

    with pytest.raises(FileTooLarge) as caught:
        await h.attach(b"x" * (MAX_FILE_BYTES + 1), "text/plain")

    assert isinstance(caught.value, PayloadTooLargeError)
    assert h.store.objects == {}
    assert h.files.rows == []


async def test_upload_at_exactly_the_file_limit_is_accepted(h: Harness) -> None:
    await h.put(None)

    result = await h.attach(b"x" * MAX_FILE_BYTES, "text/plain")

    assert result.outcome is DocumentOutcome.CONTENT_CHANGED


async def test_empty_upload_is_rejected(h: Harness) -> None:
    await h.put(None)

    with pytest.raises(EmptyFile):
        await h.attach(b"", "text/plain")

    assert h.store.objects == {}


async def test_upload_to_missing_document_is_not_found(h: Harness) -> None:
    await h.service.upsert_collection(SESSION, NS, "c", CollectionUpsert())

    with pytest.raises(DocumentNotFound):
        await h.attach(key="missing")

    assert h.store.objects == {}


async def test_upload_to_missing_collection_is_not_found(h: Harness) -> None:
    with pytest.raises(CollectionNotFound):
        await h.attach()


async def test_upload_in_other_namespace_is_not_found(h: Harness) -> None:
    await h.put(None)

    with pytest.raises(CollectionNotFound):
        await h.service.attach_file(
            SESSION, APP, uuid.uuid4(), "c", "d", data=b"x", mime_type="text/plain"
        )


async def test_upload_takes_write_fence_before_writing_object(h: Harness) -> None:
    await h.put(None)
    h.events.clear()

    await h.attach()

    assert h.events.index("fence") < h.events.index("put")


async def test_failed_upload_object_write_leaves_rows_untouched(h: Harness) -> None:
    await h.put("hello")
    before = h.only_doc().content_hash
    h.store.fail_on_put = True

    with pytest.raises(OSError, match="disk full"):
        await h.attach(b"new", "text/plain")

    assert h.only_doc().content_hash == before
    assert len(h.files.rows) == 1
    assert h.current_files()[0].superseded_at is None


async def test_upload_supersedes_between_object_write_and_new_row(h: Harness) -> None:
    await h.put(None)
    await h.attach(b"first", "text/plain")
    h.events.clear()

    await h.attach(b"second", "text/plain")

    assert h.events.index("put") < h.events.index("supersede") < h.events.index("insert_file")
