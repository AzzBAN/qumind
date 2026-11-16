"""Fetch requests against real Postgres (spec D29, plan P1-30e): the state a ``POST`` leaves."""

import pytest
from sqlalchemy import text

from qumind.core.documents.errors import CollectionNotFound, DocumentNotFound, InvalidFetchUrl
from qumind.core.documents.hashing import hash_bytes, hash_text
from qumind.core.documents.schemas import (
    CollectionUpsert,
    DocumentOutcome,
    DocumentUpsert,
    FetchFollowUp,
    IndexFollowUp,
)
from qumind.core.ingestion.tasks import FETCH_FILE_TASK, fetch_job_id
from qumind.core.tenancy.models import NamespaceStatus
from tests.integration.conftest import DbUrls
from tests.integration.documents.fetch_rig import (
    COLLECTION,
    DOC,
    MARKDOWN,
    OTHER_URL,
    URL,
    FetchRig,
)
from tests.integration.seeding import owner_engine, set_namespace_status

pytestmark = pytest.mark.integration


async def test_fetch_request_records_pending_current_source_and_clears_content_hash(
    fetch_rig: FetchRig,
) -> None:
    rig = fetch_rig
    await rig.put(MARKDOWN)

    result = await rig.request()

    row, files = await rig.doc_row(), await rig.file_rows()
    current = await rig.current_file()
    assert result.outcome is DocumentOutcome.FETCH_QUEUED
    assert (row["status"], row["content_hash"], row["index_error"]) == ("pending", None, None)
    assert isinstance(result.follow_up, FetchFollowUp)
    assert result.follow_up.file_id == current["id"]
    assert (current["origin"], current["status"], current["source_url"]) == (
        "fetch",
        "pending",
        URL,
    )
    assert (current["content_hash"], current["size_bytes"], current["mime_type"]) == (None,) * 3
    assert [r["origin"] for r in files] == ["inline", "fetch"]
    assert files[0]["superseded_at"] is not None


async def test_fetch_request_enqueues_one_fetch_task_with_deterministic_job_id(
    fetch_rig: FetchRig,
) -> None:
    rig = fetch_rig
    await rig.put()

    result = await rig.request()

    assert isinstance(result.follow_up, FetchFollowUp)
    (task,) = rig.queue.pending
    assert (task.name, task.job_id) == (FETCH_FILE_TASK, fetch_job_id(result.follow_up.file_id))
    assert task.args == {
        "namespace_id": str(rig.ns),
        "file_id": str(result.follow_up.file_id),
    }


async def test_fetch_request_requires_existing_document(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    with pytest.raises(CollectionNotFound):
        await rig.request()
    async with rig.db.unit_of_work(rig.ctx()) as s:
        await rig.documents.upsert_collection(s, rig.ns, COLLECTION, CollectionUpsert())

    with pytest.raises(DocumentNotFound):
        await rig.request()

    assert rig.queue.pending == ()


async def test_fetch_request_rejects_unfetchable_url_without_writing(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    await rig.put(MARKDOWN)

    with pytest.raises(InvalidFetchUrl):
        await rig.request("http://files.example.com/a.md")

    assert [r["origin"] for r in await rig.file_rows()] == ["inline"]
    assert (await rig.doc_row())["content_hash"] == hash_text(MARKDOWN)
    assert rig.queue.pending == ()


async def test_fetch_request_on_frozen_namespace_is_accepted(
    fetch_rig: FetchRig, migrated_db: DbUrls
) -> None:
    rig = fetch_rig
    await rig.put()
    async with owner_engine(migrated_db) as eng:
        await set_namespace_status(eng, rig.world.app, rig.ns, NamespaceStatus.FROZEN.value)

    result = await rig.request()

    assert result.outcome is DocumentOutcome.FETCH_QUEUED
    assert (await rig.current_file())["status"] == "pending"


async def test_repost_same_url_while_pending_coalesces(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    await rig.put()
    first = await rig.request()

    again = await rig.request(URL + "#fragment")

    assert isinstance(first.follow_up, FetchFollowUp)
    assert again.follow_up == first.follow_up
    assert again.outcome is DocumentOutcome.FETCH_QUEUED
    assert len(await rig.file_rows()) == 1
    assert len(rig.queue.pending) == 1  # the second enqueue deduplicated on the job ID


async def test_repost_different_url_while_pending_supersedes_the_pending_fetch(
    fetch_rig: FetchRig,
) -> None:
    rig = fetch_rig
    await rig.put()
    first = await rig.request()

    second = await rig.request(OTHER_URL)

    assert first.follow_up != second.follow_up
    rows = await rig.file_rows()
    assert [r["superseded_at"] is not None for r in rows] == [True, False]
    assert (await rig.current_file())["source_url"] == OTHER_URL


async def test_repost_after_stored_creates_new_fetch(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    await rig.put()
    first = await rig.request()
    assert isinstance(first.follow_up, FetchFollowUp)
    await rig.run_fetch(first.follow_up.file_id)

    again = await rig.request()

    assert isinstance(again.follow_up, FetchFollowUp)
    assert again.follow_up.file_id != first.follow_up.file_id
    assert again.outcome is DocumentOutcome.FETCH_QUEUED
    assert (await rig.doc_row())["content_hash"] is None
    assert len(await rig.file_rows()) == 2


async def test_inline_put_during_pending_fetch_supersedes_it(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    await rig.put()
    await rig.request()

    result = await rig.put(MARKDOWN)

    digest = hash_text(MARKDOWN)
    rows = await rig.file_rows()
    assert result.outcome is DocumentOutcome.CONTENT_CHANGED
    assert result.follow_up == IndexFollowUp(digest)
    assert [(r["origin"], r["superseded_at"] is None) for r in rows] == [
        ("fetch", False),
        ("inline", True),
    ]
    assert rows[0]["status"] == "pending"  # kept as history; never fetched into
    assert (await rig.doc_row())["content_hash"] == digest


async def test_upload_during_pending_fetch_supersedes_it(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    await rig.put()
    await rig.request()
    data = MARKDOWN.encode()

    async with rig.db.unit_of_work(rig.ctx()) as s:
        result = await rig.documents.attach_file(
            s,
            rig.world.app,
            rig.ns,
            COLLECTION,
            DOC,
            data=data,
            mime_type="text/markdown",
        )

    current = await rig.current_file()
    assert result.outcome is DocumentOutcome.CONTENT_CHANGED
    assert (current["origin"], current["content_hash"]) == ("upload", hash_bytes(data))
    assert (await rig.doc_row())["content_hash"] == hash_bytes(data)


async def test_metadata_put_on_pending_fetch_reenqueues_fetch_with_same_job_id(
    fetch_rig: FetchRig,
) -> None:
    rig = fetch_rig
    await rig.put()
    first = await rig.request()
    assert isinstance(first.follow_up, FetchFollowUp)
    task = rig.queue.take()
    assert task is not None
    rig.queue.complete(task)  # the job ID is released, as when the task ran or failed

    result = await rig.commands.put_document(
        rig.world.app, "a", COLLECTION, DOC, DocumentUpsert(title="Renamed")
    )

    assert result.outcome is DocumentOutcome.REINDEX_QUEUED
    assert result.follow_up == first.follow_up
    (requeued,) = rig.queue.pending
    assert (requeued.name, requeued.job_id) == (
        FETCH_FILE_TASK,
        fetch_job_id(first.follow_up.file_id),
    )
    assert len(await rig.file_rows()) == 1


async def test_metadata_put_on_pending_fetch_while_queued_does_not_duplicate_the_task(
    fetch_rig: FetchRig,
) -> None:
    rig = fetch_rig
    await rig.put()
    await rig.request()

    await rig.commands.put_document(
        rig.world.app, "a", COLLECTION, DOC, DocumentUpsert(title="Renamed")
    )

    assert len(rig.queue.pending) == 1


async def test_fetch_request_keeps_serving_the_previously_indexed_version(
    fetch_rig: FetchRig,
) -> None:
    rig = fetch_rig
    await rig.put(MARKDOWN)
    async with rig.db.unit_of_work(rig.ctx()) as s:
        await s.execute(
            text("UPDATE document SET indexed_content_hash = content_hash, status = 'indexed'")
        )

    await rig.request()

    row = await rig.doc_row()
    assert row["indexed_content_hash"] == hash_text(MARKDOWN)  # the old version keeps serving
    assert (row["status"], row["content_hash"]) == ("pending", None)
