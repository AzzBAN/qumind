"""``ContentSources``: the one writer of ``document_file`` rows (spec D29, plan P1-30e)."""

import uuid
from datetime import UTC, datetime
from typing import cast

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.config import FetchSettings
from qumind.core.documents.errors import FileStoreWriteFailed, InvalidFetchUrl
from qumind.core.documents.hashing import hash_bytes
from qumind.core.documents.models import (
    Document,
    DocumentFileOrigin,
    DocumentFileStatus,
    DocumentStatus,
)
from qumind.core.documents.sources import ContentSources, strip_query
from qumind.core.net import AddressPolicy
from tests.unit.core.documents.fake_stores import FakeFiles, FakeFileStore

NS = uuid.uuid4()
APP = uuid.uuid4()
SESSION = cast(AsyncSession, object())  # fakes never touch the session
URL = "https://files.example.com/a.pdf?X-Signature=secret"


def _document() -> Document:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    return Document(
        id=uuid.uuid4(),
        namespace_id=NS,
        collection_id=uuid.uuid4(),
        external_key="doc",
        path=[],
        metadata_={},
        status=DocumentStatus.PENDING.value,
        created_at=now,
        updated_at=now,
    )


def _sources() -> tuple[ContentSources, FakeFiles, FakeFileStore]:
    files, store = FakeFiles(), FakeFileStore()
    policy = AddressPolicy.from_settings(FetchSettings())
    return ContentSources(files=files, file_store=store, url_policy=policy), files, store


@pytest.mark.parametrize(
    "raw",
    [
        "http://example.com/a.pdf",
        "https://user:pw@example.com/a.pdf",
        "https://127.0.0.1/a.pdf",
        "https://example.com:8443/a.pdf",
        "https://example.com/" + "a" * 2100,
        "not a url",
        "",
    ],
)
def test_normalize_url_rejects_unfetchable_urls(raw: str) -> None:
    sources, _, _ = _sources()

    with pytest.raises(InvalidFetchUrl) as excinfo:
        sources.normalize_url(raw)

    assert raw not in str(excinfo.value) or raw == ""  # the URL is never echoed back


def test_normalize_url_drops_fragment_and_keeps_query() -> None:
    sources, _, _ = _sources()

    assert sources.normalize_url(URL + "#frag") == URL


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (URL, "https://files.example.com/a.pdf"),
        ("https://example.com/a?x=1#f", "https://example.com/a"),
        ("https://example.com/a", "https://example.com/a"),
    ],
)
def test_strip_query_removes_query_and_fragment(url: str, expected: str) -> None:
    assert strip_query(url) == expected


async def test_request_fetch_supersedes_current_and_inserts_pending_row() -> None:
    sources, files, _ = _sources()
    document = _document()
    first = await sources.request_fetch(SESSION, APP, NS, document, URL)

    second = await sources.request_fetch(SESSION, APP, NS, document, "https://example.com/b.pdf")

    assert (first.coalesced, second.coalesced) == (False, False)
    current = await files.get_current(SESSION, NS, document.id)
    assert current is not None
    assert (current.id, current.status, current.origin) == (
        second.file_id,
        DocumentFileStatus.PENDING.value,
        DocumentFileOrigin.FETCH.value,
    )
    assert current.content_hash is None
    assert len(files.rows) == 2


async def test_request_fetch_coalesces_identical_url_while_pending() -> None:
    sources, files, _ = _sources()
    document = _document()
    first = await sources.request_fetch(SESSION, APP, NS, document, URL)

    again = await sources.request_fetch(SESSION, APP, NS, document, URL + "#other-fragment")

    assert (again.file_id, again.coalesced) == (first.file_id, True)
    assert len(files.rows) == 1


async def test_request_fetch_after_failure_is_a_new_fetch() -> None:
    sources, files, _ = _sources()
    document = _document()
    first = await sources.request_fetch(SESSION, APP, NS, document, URL)
    await sources.fail_fetch(SESSION, NS, first.file_id)

    again = await sources.request_fetch(SESSION, APP, NS, document, URL)

    assert again.coalesced is False
    assert again.file_id != first.file_id
    assert len(files.rows) == 2


async def test_complete_fetch_writes_object_marks_stored_and_strips_query() -> None:
    sources, files, store = _sources()
    document = _document()
    requested = await sources.request_fetch(SESSION, APP, NS, document, URL)
    row = await files.get_current(SESSION, NS, document.id)
    assert row is not None
    body = b"hello"

    digest = await sources.complete_fetch(SESSION, NS, row, data=body, mime_type="text/plain")

    assert digest == hash_bytes(body)
    assert store.objects[row.storage_key] == body
    assert (row.status, row.size_bytes, row.mime_type) == ("stored", 5, "text/plain")
    assert row.source_url == "https://files.example.com/a.pdf"
    assert requested.file_id == row.id


async def test_complete_fetch_reports_a_file_store_write_failure_as_a_typed_error() -> None:
    sources, files, store = _sources()
    document = _document()
    await sources.request_fetch(SESSION, APP, NS, document, URL)
    row = await files.get_current(SESSION, NS, document.id)
    assert row is not None
    store.fail_on_put = True

    with pytest.raises(FileStoreWriteFailed):
        await sources.complete_fetch(SESSION, NS, row, data=b"x", mime_type="text/plain")

    assert row.status == "pending"
