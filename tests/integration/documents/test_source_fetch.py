"""``SourceFetchService`` against real Postgres with a fake downloader (spec D29, P1-30e)."""

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any, cast

import pytest
from sqlalchemy import text
from structlog.testing import capture_logs

from qumind.core.config import ChunkingSettings
from qumind.core.documents.errors import EmptyFile, FileTooLarge
from qumind.core.documents.hashing import hash_bytes, hash_text
from qumind.core.documents.schemas import DocumentOutcome, DocumentUpsert, FetchFollowUp
from qumind.core.ingestion.chunker import StructureAwareChunker
from qumind.core.ingestion.errors import (
    FetchBlocked,
    FetchFailed,
    FetchReason,
    FetchTransient,
    UnsupportedMediaType,
)
from qumind.core.ingestion.fetcher import FetchedFile
from qumind.core.ingestion.parsers import MediaType
from qumind.core.ingestion.service import IndexingService, IndexOutcome
from qumind.core.ingestion.source_fetch import FetchOutcome
from qumind.core.ingestion.tasks import INDEX_DOCUMENT_TASK, index_job_id
from qumind.core.jobs.handlers import TaskHandlers
from qumind.core.jobs.tasks import RetryDelays, RetryTask
from qumind.core.llm.embedder import Embedder
from qumind.core.metering.service import MeteringService
from qumind.core.tenancy.errors import NamespacePurging
from qumind.core.tenancy.models import NamespaceStatus
from tests.fakes.fetcher import DEFAULT_BODY
from tests.fakes.model_server import FakeModelServer
from tests.integration.documents.fetch_rig import COLLECTION, DOC, MARKDOWN, URL, FetchRig
from tests.integration.seeding import owner_engine, set_namespace_status
from tests.integration.topic_stack import (
    gateway_for,
    indexing_server,
    role_models,
    topic_extractor,
)
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration

SECRET = "sekret-token"  # noqa: S105  # the query-string value in URL; must never leak
HOST = "files.example.com"
NOT_FOUND = FetchFailed(FetchReason.HTTP_STATUS, http_status=404)


async def requested(rig: FetchRig, url: str = URL) -> uuid.UUID:
    result = await rig.request(url)
    assert isinstance(result.follow_up, FetchFollowUp)
    return result.follow_up.file_id


async def test_fetch_success_stores_object_marks_stored_and_enqueues_index(
    fetch_rig: FetchRig,
) -> None:
    rig = fetch_rig
    await rig.put()
    file_id = await requested(rig)
    fetch_task = rig.queue.take()
    assert fetch_task is not None
    rig.queue.complete(fetch_task)

    result = await rig.run_fetch(file_id)

    digest = hash_bytes(DEFAULT_BODY)
    current, doc = await rig.current_file(), await rig.doc_row()
    assert result.outcome is FetchOutcome.STORED
    assert (current["status"], current["content_hash"], current["size_bytes"]) == (
        "stored",
        digest,
        len(DEFAULT_BODY),
    )
    assert current["mime_type"] == "text/markdown"
    assert rig.store.objects[str(current["storage_key"])] == DEFAULT_BODY
    assert (doc["content_hash"], doc["status"]) == (digest, "pending")
    (task,) = rig.queue.pending
    assert isinstance(doc["id"], uuid.UUID)
    assert (task.name, task.job_id) == (INDEX_DOCUMENT_TASK, index_job_id(doc["id"], digest))
    assert task.args["expected_hash"] == digest


async def test_stored_row_source_url_has_no_query_string(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    await rig.put()
    file_id = await requested(rig)
    assert (await rig.current_file())["source_url"] == URL  # kept while pending

    await rig.run_fetch(file_id)

    assert (await rig.current_file())["source_url"] == f"https://{HOST}/a.md"


async def test_failed_row_keeps_full_url_for_a_refetch(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    await rig.put()
    file_id = await requested(rig)
    rig.fetcher.result = NOT_FOUND

    await rig.run_fetch(file_id)

    assert (await rig.current_file())["source_url"] == URL


async def test_fetched_once_duplicate_task_is_already_done(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    await rig.put()
    file_id = await requested(rig)

    first = await rig.run_fetch(file_id)
    second = await rig.run_fetch(file_id)

    assert (first.outcome, second.outcome) == (FetchOutcome.STORED, FetchOutcome.ALREADY_DONE)
    assert len(rig.fetcher.calls) == 1


async def test_fetch_for_superseded_source_downloads_nothing(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    await rig.put()
    file_id = await requested(rig)
    await rig.put(MARKDOWN)  # an inline PUT supersedes the pending fetch

    result = await rig.run_fetch(file_id)

    assert result.outcome is FetchOutcome.STALE
    assert rig.fetcher.calls == []


async def test_superseded_during_download_writes_no_row_change(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    await rig.put()
    file_id = await requested(rig)
    fetch_key = str((await rig.current_file())["storage_key"])

    async def supersede() -> None:
        await rig.put(MARKDOWN)

    rig.fetcher.during = supersede

    result = await rig.run_fetch(file_id)

    rows = {r["id"]: r for r in await rig.file_rows()}
    assert result.outcome is FetchOutcome.STALE
    assert (rows[file_id]["status"], rows[file_id]["content_hash"]) == ("pending", None)
    assert fetch_key not in rig.store.objects
    assert (await rig.doc_row())["content_hash"] == hash_text(MARKDOWN)


async def test_document_deleted_during_download_writes_no_object(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    await rig.put()
    file_id = await requested(rig)

    async def delete_document() -> None:
        async with rig.db.unit_of_work(rig.ctx()) as s:
            await rig.deletion.delete_document(s, rig.world.app, rig.ns, COLLECTION, DOC)

    rig.fetcher.during = delete_document

    result = await rig.run_fetch(file_id)

    assert result.outcome is FetchOutcome.MISSING
    assert rig.store.objects == {}


async def test_download_holds_no_open_database_transaction(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    await rig.put()
    file_id = await requested(rig)
    open_during_download: list[int] = []

    async def probe() -> None:
        open_during_download.append(await rig.open_app_transactions())

    rig.fetcher.during = probe

    await rig.run_fetch(file_id)

    assert open_during_download == [0]


async def test_fetch_failure_marks_document_failed_and_keeps_serving_previous_version(
    fetch_rig: FetchRig,
) -> None:
    rig = fetch_rig
    await rig.put(MARKDOWN)
    digest = hash_text(MARKDOWN)
    async with rig.db.unit_of_work(rig.ctx()) as s:
        await s.execute(
            text("UPDATE document SET indexed_content_hash = content_hash, status = 'indexed'")
        )
    file_id = await requested(rig)
    rig.fetcher.result = NOT_FOUND

    result = await rig.run_fetch(file_id)

    doc, current = await rig.doc_row(), await rig.current_file()
    assert (result.outcome, result.error_code) == (FetchOutcome.FAILED, "fetch_failed")
    assert (doc["status"], doc["content_hash"], doc["indexed_content_hash"]) == (
        "failed",
        None,
        digest,
    )
    assert doc["index_error"] == {
        "code": "fetch_failed",
        "message": "The file could not be fetched",
        "data": {"reason": "http_status", "http_status": 404},
    }
    assert current["status"] == "failed"


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (FetchBlocked(), "fetch_blocked"),
        (FileTooLarge(), "file_too_large"),
        (EmptyFile(), "empty_file"),
        (UnsupportedMediaType(supported=["text/plain"]), "unsupported_media_type"),
        (FetchFailed(FetchReason.TLS_ERROR), "fetch_failed"),
    ],
    ids=lambda p: type(p).__name__ if isinstance(p, Exception) else p,
)
async def test_permanent_failure_parks_without_retry(
    fetch_rig: FetchRig, error: Exception, code: str
) -> None:
    rig = fetch_rig
    await rig.put()
    file_id = await requested(rig)
    rig.fetcher.result = error

    result = await rig.run_fetch(file_id, final=False)  # not the last attempt, still parked

    assert (result.outcome, result.error_code) == (FetchOutcome.FAILED, code)
    assert len(rig.fetcher.calls) == 1
    assert (await rig.current_file())["status"] == "failed"
    assert (await rig.doc_row())["status"] == "failed"


async def test_fetch_blocked_parks_without_retry(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    await rig.put()
    file_id = await requested(rig)
    rig.fetcher.result = FetchBlocked()

    result = await rig.run_fetch(file_id, final=False)

    doc = await rig.doc_row()
    assert (result.outcome, result.error_code) == (FetchOutcome.FAILED, "fetch_blocked")
    assert doc["index_error"] == {"code": "fetch_blocked", "message": "The URL is not allowed"}


async def test_transient_failure_propagates_until_final_attempt(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    await rig.put()
    file_id = await requested(rig)
    rig.fetcher.result = FetchTransient(FetchReason.TIMEOUT)

    with pytest.raises(FetchTransient):
        await rig.run_fetch(file_id, final=False)

    doc = await rig.doc_row()
    assert (await rig.current_file())["status"] == "pending"
    assert (doc["status"], doc["index_error"]) == ("pending", None)


async def test_transient_failure_on_final_attempt_parks_fetch_failed(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    await rig.put()
    file_id = await requested(rig)
    rig.fetcher.result = FetchTransient(FetchReason.HTTP_STATUS, http_status=503)

    result = await rig.run_fetch(file_id, final=True)

    doc = await rig.doc_row()
    assert (result.outcome, result.error_code) == (FetchOutcome.FAILED, "fetch_failed")
    assert doc["index_error"] == {
        "code": "fetch_failed",
        "message": "The file could not be fetched",
        "data": {"reason": "http_status", "http_status": 503},
    }
    assert (await rig.current_file())["status"] == "failed"


async def test_failure_after_supersede_records_nothing(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    await rig.put()
    file_id = await requested(rig)

    async def supersede() -> None:
        await rig.put(MARKDOWN)

    rig.fetcher.during = supersede
    rig.fetcher.result = FetchFailed(FetchReason.HTTP_STATUS, http_status=500)

    result = await rig.run_fetch(file_id)

    doc = await rig.doc_row()
    assert result.outcome is FetchOutcome.STALE
    assert (doc["status"], doc["index_error"]) == ("pending", None)


async def test_metadata_put_on_failed_fetch_requeues_fetch(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    await rig.put()
    file_id = await requested(rig)
    rig.fetcher.result = NOT_FOUND
    await rig.run_fetch(file_id)

    result = await rig.commands.put_document(
        rig.world.app, "a", COLLECTION, DOC, DocumentUpsert(title="Retry")
    )

    doc = await rig.doc_row()
    assert result.outcome is DocumentOutcome.REINDEX_QUEUED
    assert result.follow_up == FetchFollowUp(file_id)
    assert (doc["status"], doc["index_error"]) == ("pending", None)
    assert (await rig.current_file())["status"] == "pending"
    rig.fetcher.result = FetchedFile(DEFAULT_BODY, MediaType.MARKDOWN)
    assert (await rig.run_fetch(file_id)).outcome is FetchOutcome.STORED


async def test_fetch_aborts_when_namespace_purging(
    fetch_rig: FetchRig, migrated_db: DbUrls
) -> None:
    rig = fetch_rig
    await rig.put()
    file_id = await requested(rig)
    async with owner_engine(migrated_db) as eng:
        await set_namespace_status(eng, rig.world.app, rig.ns, NamespaceStatus.PURGING.value)

    with pytest.raises(NamespacePurging):
        await rig.run_fetch(file_id)

    assert rig.fetcher.calls == []
    assert rig.store.objects == {}


async def test_fetch_aborts_when_namespace_starts_purging_during_download(
    fetch_rig: FetchRig, migrated_db: DbUrls
) -> None:
    rig = fetch_rig
    await rig.put()
    file_id = await requested(rig)

    async def purge() -> None:
        async with owner_engine(migrated_db) as eng:
            await set_namespace_status(eng, rig.world.app, rig.ns, NamespaceStatus.PURGING.value)

    rig.fetcher.during = purge

    with pytest.raises(NamespacePurging):
        await rig.run_fetch(file_id)

    assert rig.store.objects == {}
    assert (await rig.current_file())["status"] == "pending"


async def test_fetch_on_frozen_namespace_stores_the_file(
    fetch_rig: FetchRig, migrated_db: DbUrls
) -> None:
    rig = fetch_rig
    await rig.put()
    file_id = await requested(rig)
    async with owner_engine(migrated_db) as eng:
        await set_namespace_status(eng, rig.world.app, rig.ns, NamespaceStatus.FROZEN.value)

    result = await rig.run_fetch(file_id)

    assert result.outcome is FetchOutcome.STORED


async def test_fetch_task_with_other_namespace_file_id_is_missing(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    await rig.put()
    file_id = await requested(rig)

    result = await rig.fetch.fetch_source(rig.world.ns_b, file_id)

    assert result.outcome is FetchOutcome.MISSING
    assert rig.fetcher.calls == []
    assert (await rig.current_file())["status"] == "pending"


async def test_fetch_task_for_unknown_file_is_missing(fetch_rig: FetchRig) -> None:
    result = await fetch_rig.run_fetch(uuid.uuid4())

    assert result.outcome is FetchOutcome.MISSING


@pytest.mark.parametrize(
    "error",
    [
        FetchFailed(FetchReason.HTTP_STATUS, http_status=403),
        FetchBlocked(),
        FetchTransient(FetchReason.TIMEOUT),
        FileTooLarge(),
        EmptyFile(),
        UnsupportedMediaType(supported=["text/plain"]),
    ],
    ids=lambda e: type(e).__name__,
)
async def test_index_error_never_contains_url(fetch_rig: FetchRig, error: Exception) -> None:
    rig = fetch_rig
    await rig.put()
    file_id = await requested(rig)
    rig.fetcher.result = error

    with capture_logs() as logs:
        await rig.run_fetch(file_id, final=True)

    stored = json.dumps((await rig.doc_row())["index_error"])
    logged = json.dumps(logs, default=str)
    for leaked in (SECRET, HOST, "https://", "X-Signature"):
        assert leaked not in stored
        assert leaked not in logged


# --- the index task meeting a fetch ---------------------------------------------------


@pytest.fixture
async def indexing(fetch_rig: FetchRig) -> AsyncIterator[tuple[IndexingService, FakeModelServer]]:
    server = indexing_server()
    async with server.client(timeout=None) as client:
        gateway = gateway_for(client)
        yield (
            IndexingService(
                db=fetch_rig.db,
                file_store=fetch_rig.store,
                embedder=Embedder(gateway, dimensions=1024),
                chunker=StructureAwareChunker(ChunkingSettings(), max_chunks=100),
                recorders=MeteringService(fetch_rig.db, role_models(), "USD"),
                topic_extractor=topic_extractor(gateway),
            ),
            server,
        )


async def test_index_task_while_fetch_pending_is_stale_and_keeps_status(
    fetch_rig: FetchRig, indexing: tuple[IndexingService, FakeModelServer]
) -> None:
    rig, (service, server) = fetch_rig, indexing
    created = await rig.put(MARKDOWN)
    await requested(rig)

    result = await service.index_document(rig.ns, created.document_id, hash_text(MARKDOWN))

    doc = await rig.doc_row()
    assert result.outcome is IndexOutcome.STALE
    assert (doc["status"], doc["content_hash"]) == ("pending", None)
    assert len(server.requests) == 0


async def test_fetched_bytes_equal_to_indexed_version_heal_without_embedding(
    fetch_rig: FetchRig, indexing: tuple[IndexingService, FakeModelServer]
) -> None:
    rig, (service, server) = fetch_rig, indexing
    created = await rig.put(MARKDOWN)
    digest = hash_text(MARKDOWN)
    first = await service.index_document(rig.ns, created.document_id, digest)
    assert first.outcome is IndexOutcome.INDEXED
    embed_requests = len(server.requests)
    file_id = await requested(rig)
    rig.fetcher.result = FetchedFile(MARKDOWN.encode(), MediaType.MARKDOWN)

    fetched = await rig.run_fetch(file_id)
    healed = await service.index_document(rig.ns, created.document_id, digest)

    doc = await rig.doc_row()
    assert fetched.outcome is FetchOutcome.STORED
    assert healed.outcome is IndexOutcome.ALREADY_INDEXED
    assert (doc["status"], doc["content_hash"], doc["indexed_content_hash"]) == (
        "indexed",
        digest,
        digest,
    )
    assert len(server.requests) == embed_requests  # no second embedding


async def test_fetched_content_is_indexed_end_to_end(
    fetch_rig: FetchRig, indexing: tuple[IndexingService, FakeModelServer]
) -> None:
    rig, (service, _) = fetch_rig, indexing
    created = await rig.put()
    file_id = await requested(rig)
    await rig.run_fetch(file_id)
    digest = hash_bytes(DEFAULT_BODY)

    result = await service.index_document(rig.ns, created.document_id, digest)

    doc = await rig.doc_row()
    assert result.outcome is IndexOutcome.INDEXED
    assert (doc["status"], doc["indexed_content_hash"]) == ("indexed", digest)


async def test_superseding_a_pending_fetch_strips_its_url_query(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    await rig.put()
    await requested(rig)

    await rig.put(MARKDOWN)

    fetch_rows = [r for r in await rig.file_rows() if r["origin"] == "fetch"]
    assert [r["source_url"] for r in fetch_rows] == [f"https://{HOST}/a.md"]
    assert fetch_rows[0]["superseded_at"] is not None


async def test_superseding_a_failed_fetch_strips_its_url_query(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    await rig.put()
    file_id = await requested(rig)
    rig.fetcher.result = NOT_FOUND
    await rig.run_fetch(file_id)

    await rig.request("https://files.example.com/b.md?X-Signature=other-secret")

    failed = [r for r in await rig.file_rows() if r["id"] == file_id]
    assert [r["source_url"] for r in failed] == [f"https://{HOST}/a.md"]
    current = await rig.current_file()
    assert current["source_url"] == "https://files.example.com/b.md?X-Signature=other-secret"


async def test_park_raises_when_the_row_cannot_be_marked_failed(
    fetch_rig: FetchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = fetch_rig
    await rig.put()
    file_id = await requested(rig)
    rig.fetcher.result = NOT_FOUND

    async def refuse(*_args: object, **_kwargs: object) -> bool:
        return False

    monkeypatch.setattr(rig.fetch._sources, "fail_fetch", refuse)

    with pytest.raises(RuntimeError, match="fail_fetch"):
        await rig.run_fetch(file_id)


async def test_park_raises_when_the_document_cannot_be_marked_failed(
    fetch_rig: FetchRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = fetch_rig
    await rig.put()
    file_id = await requested(rig)
    rig.fetcher.result = NOT_FOUND

    async def refuse(*_args: object, **_kwargs: object) -> bool:
        return False

    monkeypatch.setattr(rig.fetch._documents, "mark_fetch_failed", refuse)

    with pytest.raises(RuntimeError, match="mark_fetch_failed"):
        await rig.run_fetch(file_id)


async def test_file_store_failure_on_final_attempt_parks_fetch_failed(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    await rig.put()
    file_id = await requested(rig)
    rig.store.fail_on_put = True

    result = await rig.run_fetch(file_id, final=True)

    doc = await rig.doc_row()
    assert (result.outcome, result.error_code) == (FetchOutcome.FAILED, "fetch_failed")
    assert doc["status"] == "failed"
    assert doc["index_error"] == {
        "code": "fetch_failed",
        "message": "The file could not be fetched",
        "data": {"reason": "storage_failed"},
    }
    assert (await rig.current_file())["status"] == "failed"


async def test_file_store_failure_before_final_attempt_is_transient_and_writes_nothing(
    fetch_rig: FetchRig,
) -> None:
    rig = fetch_rig
    await rig.put()
    file_id = await requested(rig)
    rig.store.fail_on_put = True

    with pytest.raises(FetchTransient) as raised:
        await rig.run_fetch(file_id, final=False)

    assert raised.value.reason is FetchReason.STORAGE_FAILED
    assert (await rig.current_file())["status"] == "pending"
    assert (await rig.doc_row())["status"] == "pending"


async def test_fetch_task_retries_storage_failure_through_all_attempts_to_storage_failed(
    fetch_rig: FetchRig,
) -> None:
    rig = fetch_rig
    await rig.put()
    file_id = await requested(rig)
    rig.store.fail_on_put = True
    handlers = TaskHandlers(
        indexing=cast(Any, None),
        fetches=rig.fetch,
        cleanup=cast(Any, None),
        jobs=cast(Any, None),
        sweeper=cast(Any, None),
        max_attempts=3,
        retry_delays=RetryDelays(base_s=1.0, max_s=10.0, jitter=lambda _: 0.0),
    )
    args = {"namespace_id": str(rig.ns), "file_id": str(file_id)}

    for attempt in (1, 2):
        with pytest.raises(RetryTask):
            await handlers.fetch_file(args, attempt=attempt)
        assert (await rig.doc_row())["status"] == "pending"
    await handlers.fetch_file(args, attempt=3)

    doc = await rig.doc_row()
    assert doc["status"] == "failed"
    assert doc["index_error"] == {
        "code": "fetch_failed",
        "message": "The file could not be fetched",
        "data": {"reason": "storage_failed"},
    }
    assert (await rig.current_file())["status"] == "failed"


async def test_expire_fetch_parks_a_pending_fetch_as_expired(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    await rig.put()
    file_id = await requested(rig)

    result = await rig.fetch.expire_fetch(rig.ns, file_id)

    doc = await rig.doc_row()
    assert (result.outcome, result.error_code) == (FetchOutcome.FAILED, "fetch_failed")
    assert doc["index_error"] == {
        "code": "fetch_failed",
        "message": "The file could not be fetched",
        "data": {"reason": "expired"},
    }
    assert (await rig.current_file())["status"] == "failed"


async def test_expire_fetch_on_a_finished_fetch_is_a_no_op(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    await rig.put()
    file_id = await requested(rig)
    await rig.run_fetch(file_id)

    result = await rig.fetch.expire_fetch(rig.ns, file_id)

    assert result.outcome is FetchOutcome.ALREADY_DONE
    assert (await rig.current_file())["status"] == "stored"
