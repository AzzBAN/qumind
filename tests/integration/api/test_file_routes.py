"""File upload and stored-file cleanup through the real DB as the non-owner role (P1-29)."""

import asyncio
import uuid

import httpx
import pytest
from sqlalchemy import text

from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.documents.repo import DocumentRepo
from qumind.core.documents.service import CleanupOutcome
from qumind.core.documents.tasks import DELETE_STORED_FILES_TASK
from qumind.core.ingestion.commands import DocumentCommands
from qumind.core.ingestion.tasks import FETCH_FILE_TASK, INDEX_DOCUMENT_TASK, index_job_id
from qumind.core.jobs.queue import InMemoryTaskQueue
from tests.fakes.file_store import FakeFileStore
from tests.integration.api.conftest import MAX_FILE_BYTES, SeedApp, SeededApp
from tests.integration.api.test_document_routes import (
    COLLECTION_URL,
    DOCUMENT_URL,
    CommitProbingQueue,
    _drain,
    _namespace_id,
    _rows,
    _setup,
)

pytestmark = pytest.mark.integration

FILES_URL = f"{DOCUMENT_URL}/files"
PDF = b"%PDF-1.7 fake pdf bytes"


@pytest.fixture
def queue(app_db: Database) -> CommitProbingQueue:
    return CommitProbingQueue(app_db)


async def _create_empty_document(api: httpx.AsyncClient, app: SeededApp) -> None:
    response = await api.put(DOCUMENT_URL, json={"title": "T"}, headers=app.headers)
    assert response.status_code == 200
    assert response.json()["outcome"] == "created"


async def _upload(
    api: httpx.AsyncClient,
    app: SeededApp,
    data: bytes = PDF,
    content_type: str = "application/pdf",
    url: str = FILES_URL,
) -> httpx.Response:
    return await api.post(url, files={"file": ("f", data, content_type)}, headers=app.headers)


async def _mark_indexed(db: Database, app: SeededApp) -> None:
    ns = await _namespace_id(db, app)
    async with db.unit_of_work(RlsContext(namespace_id=ns)) as s:
        await s.execute(
            text("UPDATE document SET indexed_content_hash = content_hash, status = 'indexed'")
        )


async def _run_cleanup(
    commands: DocumentCommands, queue: InMemoryTaskQueue
) -> list[CleanupOutcome]:
    outcomes = []
    while (task := queue.take()) is not None:
        if task.name == DELETE_STORED_FILES_TASK:
            outcomes.append(
                await commands.delete_stored_files(
                    uuid.UUID(task.args["namespace_id"]),
                    uuid.UUID(task.args["storage_deletion_id"]),
                )
            )
        queue.complete(task)
    return outcomes


async def test_upload_pdf_stores_file_and_enqueues_index(
    api: httpx.AsyncClient,
    seed_app: SeedApp,
    queue: CommitProbingQueue,
    file_store: FakeFileStore,
    app_db: Database,
) -> None:
    app = await _setup(api, seed_app)
    await _create_empty_document(api, app)

    response = await _upload(api, app)

    assert response.status_code == 200
    assert response.json() == {"document": "doc", "status": "pending", "outcome": "content_changed"}
    (doc,) = await _rows(app_db, app, "SELECT id, content_hash FROM document")
    (row,) = await _rows(
        app_db,
        app,
        "SELECT origin, mime_type, size_bytes, status, content_hash, storage_key, superseded_at"
        " FROM document_file",
    )
    assert (row["origin"], row["mime_type"], row["size_bytes"], row["status"]) == (
        "upload",
        "application/pdf",
        len(PDF),
        "stored",
    )
    assert row["content_hash"] == doc["content_hash"]
    assert row["superseded_at"] is None
    assert file_store.objects == {str(row["storage_key"]): PDF}
    (task,) = queue.pending
    assert task.name == INDEX_DOCUMENT_TASK
    assert task.job_id == index_job_id(uuid.UUID(str(doc["id"])), str(doc["content_hash"]))
    assert queue.committed_at_enqueue == [True]


async def test_upload_over_limit_returns_413(
    api: httpx.AsyncClient,
    seed_app: SeedApp,
    queue: InMemoryTaskQueue,
    file_store: FakeFileStore,
    app_db: Database,
) -> None:
    app = await _setup(api, seed_app)
    await _create_empty_document(api, app)

    response = await _upload(api, app, b"x" * (MAX_FILE_BYTES + 1), "text/plain")

    assert response.status_code == 413
    assert response.json()["code"] == "file_too_large"
    assert file_store.objects == {}
    assert queue.pending == ()
    assert await _rows(app_db, app, "SELECT 1 FROM document_file") == []
    (doc,) = await _rows(app_db, app, "SELECT content_hash FROM document")
    assert doc["content_hash"] is None


async def test_upload_at_the_limit_is_stored_whole(
    api: httpx.AsyncClient, seed_app: SeedApp, file_store: FakeFileStore
) -> None:
    app = await _setup(api, seed_app)
    await _create_empty_document(api, app)
    data = b"y" * MAX_FILE_BYTES

    response = await _upload(api, app, data, "text/plain")

    assert response.status_code == 200
    assert list(file_store.objects.values()) == [data]  # never truncated


async def test_unsupported_type_returns_415(
    api: httpx.AsyncClient,
    seed_app: SeedApp,
    queue: InMemoryTaskQueue,
    file_store: FakeFileStore,
    app_db: Database,
) -> None:
    app = await _setup(api, seed_app)
    await _create_empty_document(api, app)

    response = await _upload(api, app, b"\x89PNG", "image/png")

    assert response.status_code == 415
    body = response.json()
    assert body["code"] == "unsupported_media_type"
    assert "application/pdf" in body["data"]["supported"]
    assert file_store.objects == {}
    assert queue.pending == ()
    assert await _rows(app_db, app, "SELECT 1 FROM document_file") == []


async def test_malformed_multipart_returns_400(
    api: httpx.AsyncClient, seed_app: SeedApp, file_store: FakeFileStore
) -> None:
    app = await _setup(api, seed_app)
    await _create_empty_document(api, app)

    response = await api.post(
        FILES_URL,
        content=b"--x\r\nnot a part",
        headers={**app.headers, "Content-Type": "multipart/form-data; boundary=BOUNDARY"},
    )

    assert response.status_code == 400
    assert response.json()["code"] == "malformed_request"
    assert file_store.objects == {}


async def test_upload_without_file_part_returns_422(
    api: httpx.AsyncClient, seed_app: SeedApp
) -> None:
    app = await _setup(api, seed_app)
    await _create_empty_document(api, app)

    response = await api.post(FILES_URL, data={"note": "x"}, headers=app.headers)

    assert response.status_code == 422


async def test_empty_upload_returns_422(
    api: httpx.AsyncClient, seed_app: SeedApp, file_store: FakeFileStore
) -> None:
    app = await _setup(api, seed_app)
    await _create_empty_document(api, app)

    response = await _upload(api, app, b"", "text/plain")

    assert response.status_code == 422
    assert response.json()["code"] == "empty_file"
    assert file_store.objects == {}


async def test_upload_to_missing_document_returns_404(
    api: httpx.AsyncClient, seed_app: SeedApp, file_store: FakeFileStore
) -> None:
    app = await _setup(api, seed_app)

    response = await _upload(api, app)

    assert response.status_code == 404
    assert response.json()["code"] == "document_not_found"
    assert file_store.objects == {}


async def test_upload_to_missing_collection_returns_404(
    api: httpx.AsyncClient, seed_app: SeedApp
) -> None:
    app = await _setup(api, seed_app)

    response = await _upload(api, app, url=f"{COLLECTION_URL}-x/documents/doc/files")

    assert response.status_code == 404
    assert response.json()["code"] == "collection_not_found"


async def test_upload_to_document_in_other_namespace_returns_404(
    api: httpx.AsyncClient,
    seed_app: SeedApp,
    queue: InMemoryTaskQueue,
    file_store: FakeFileStore,
    app_db: Database,
) -> None:
    owner = await _setup(api, seed_app, "a")
    await _create_empty_document(api, owner)
    (before,) = await _rows(app_db, owner, "SELECT id, content_hash, status FROM document")
    # The other client app owns a real namespace and collection with the same external keys,
    # but no document under that key, so the 404 comes from its own scope, not a missing tree.
    other = await _setup(api, seed_app, "b")

    response = await _upload(api, other)

    assert response.status_code == 404
    assert response.json()["code"] == "document_not_found"
    assert file_store.objects == {}
    assert queue.pending == ()
    assert await _rows(app_db, owner, "SELECT 1 FROM document_file") == []
    assert await _rows(app_db, owner, "SELECT id, content_hash, status FROM document") == [before]
    assert await _rows(app_db, other, "SELECT 1 FROM document") == []


async def test_upload_requires_valid_api_key(api: httpx.AsyncClient) -> None:
    response = await api.post(
        FILES_URL,
        files={"file": ("f", b"x", "text/plain")},
        headers={"Authorization": "Bearer nope"},
    )

    assert response.status_code == 401


async def test_upload_in_purging_namespace_returns_404(
    api: httpx.AsyncClient, seed_app: SeedApp, app_db: Database
) -> None:
    app = await _setup(api, seed_app)
    await _create_empty_document(api, app)
    async with app_db.unit_of_work(RlsContext(client_app_id=app.client_app_id)) as s:
        await s.execute(text("UPDATE namespace SET status = 'purging'"))

    response = await _upload(api, app)

    assert response.status_code == 404


async def test_frozen_namespace_still_accepts_uploads(
    api: httpx.AsyncClient, seed_app: SeedApp
) -> None:
    app = await _setup(api, seed_app)
    await _create_empty_document(api, app)
    assert (await api.post("/v1/namespaces/ns/freeze", headers=app.headers)).status_code == 200

    response = await _upload(api, app)

    assert response.status_code == 200


async def test_upload_rolled_back_request_enqueues_nothing(
    api_no_raise: httpx.AsyncClient,
    api: httpx.AsyncClient,
    seed_app: SeedApp,
    queue: InMemoryTaskQueue,
    file_store: FakeFileStore,
    app_db: Database,
) -> None:
    app = await _setup(api, seed_app)
    await _create_empty_document(api, app)
    file_store.fail_on_put = True

    response = await _upload(api_no_raise, app)

    assert response.status_code == 500
    assert queue.pending == ()
    assert await _rows(app_db, app, "SELECT 1 FROM document_file") == []
    (doc,) = await _rows(app_db, app, "SELECT content_hash FROM document")
    assert doc["content_hash"] is None


async def test_upload_supersedes_inline_source(
    api: httpx.AsyncClient, seed_app: SeedApp, file_store: FakeFileStore, app_db: Database
) -> None:
    app = await _setup(api, seed_app)
    await api.put(DOCUMENT_URL, json={"content": "# inline"}, headers=app.headers)

    response = await _upload(api, app, b"uploaded", "text/plain")

    assert response.json()["outcome"] == "content_changed"
    rows = await _rows(
        app_db, app, "SELECT origin, superseded_at IS NULL AS is_current FROM document_file"
    )
    assert sorted((r["origin"], r["is_current"]) for r in rows) == [
        ("inline", False),
        ("upload", True),
    ]
    assert sorted(file_store.objects.values()) == [b"# inline", b"uploaded"]


async def test_inline_put_supersedes_uploaded_file_and_keeps_it(
    api: httpx.AsyncClient, seed_app: SeedApp, file_store: FakeFileStore, app_db: Database
) -> None:
    app = await _setup(api, seed_app)
    await _create_empty_document(api, app)
    await _upload(api, app, PDF)

    response = await api.put(DOCUMENT_URL, json={"content": "# inline"}, headers=app.headers)

    assert response.json()["outcome"] == "content_changed"
    rows = await _rows(
        app_db, app, "SELECT origin, superseded_at IS NULL AS is_current FROM document_file"
    )
    assert sorted((r["origin"], r["is_current"]) for r in rows) == [
        ("inline", True),
        ("upload", False),
    ]
    assert PDF in file_store.objects.values()


async def test_replacing_file_keeps_previous_original(
    api: httpx.AsyncClient, seed_app: SeedApp, file_store: FakeFileStore, app_db: Database
) -> None:
    app = await _setup(api, seed_app)
    await _create_empty_document(api, app)
    await _upload(api, app, b"first", "text/plain")

    response = await _upload(api, app, b"second", "text/plain")

    assert response.json()["outcome"] == "content_changed"
    rows = await _rows(
        app_db, app, "SELECT size_bytes, superseded_at IS NULL AS is_current FROM document_file"
    )
    assert sorted((r["size_bytes"], r["is_current"]) for r in rows) == [(5, False), (6, True)]
    assert sorted(file_store.objects.values()) == [b"first", b"second"]


async def test_upload_with_same_hash_as_current_writes_nothing(
    api: httpx.AsyncClient,
    seed_app: SeedApp,
    queue: InMemoryTaskQueue,
    file_store: FakeFileStore,
    app_db: Database,
) -> None:
    app = await _setup(api, seed_app)
    await _create_empty_document(api, app)
    await _upload(api, app, b"same", "text/plain")
    await _mark_indexed(app_db, app)
    _drain(queue)

    response = await _upload(api, app, b"same", "text/plain")

    assert response.json() == {"document": "doc", "status": "indexed", "outcome": "unchanged"}
    assert queue.pending == ()
    assert len(file_store.objects) == 1
    assert len(await _rows(app_db, app, "SELECT 1 FROM document_file")) == 1


async def test_upload_with_same_hash_on_unindexed_document_returns_reindex_queued(
    api: httpx.AsyncClient, seed_app: SeedApp, queue: InMemoryTaskQueue, file_store: FakeFileStore
) -> None:
    app = await _setup(api, seed_app)
    await _create_empty_document(api, app)
    await _upload(api, app, b"same", "text/plain")
    _drain(queue)

    response = await _upload(api, app, b"same", "text/plain")

    assert response.json()["outcome"] == "reindex_queued"
    assert len(queue.pending) == 1
    assert len(file_store.objects) == 1


async def test_concurrent_attach_leaves_exactly_one_current_source(
    api: httpx.AsyncClient, seed_app: SeedApp, queue: InMemoryTaskQueue, app_db: Database
) -> None:
    app = await _setup(api, seed_app)
    await _create_empty_document(api, app)
    payloads = [f"version {i}".encode() for i in range(5)]

    responses = await asyncio.gather(*(_upload(api, app, p, "text/plain") for p in payloads))

    assert {r.status_code for r in responses} == {200}
    rows = await _rows(
        app_db, app, "SELECT content_hash, superseded_at IS NULL AS is_current FROM document_file"
    )
    current = [r for r in rows if r["is_current"]]
    assert len(rows) == 5
    assert len(current) == 1
    (doc,) = await _rows(app_db, app, "SELECT content_hash FROM document")
    assert doc["content_hash"] == current[0]["content_hash"]


async def test_delete_document_removes_stored_files(
    api: httpx.AsyncClient,
    seed_app: SeedApp,
    queue: InMemoryTaskQueue,
    commands: DocumentCommands,
    file_store: FakeFileStore,
    app_db: Database,
) -> None:
    app = await _setup(api, seed_app)
    await api.put(DOCUMENT_URL, json={"content": "# inline"}, headers=app.headers)
    await _upload(api, app, PDF)
    assert len(file_store.objects) == 2
    _drain(queue)

    assert (await api.delete(DOCUMENT_URL, headers=app.headers)).status_code == 204
    outcomes = await _run_cleanup(commands, queue)

    assert outcomes == [CleanupOutcome.DELETED]
    assert file_store.objects == {}  # replaced inline original goes too (D21 + D18)
    assert await _rows(app_db, app, "SELECT 1 FROM storage_deletion") == []


async def test_delete_document_removes_replaced_files_too(
    api: httpx.AsyncClient,
    seed_app: SeedApp,
    queue: InMemoryTaskQueue,
    commands: DocumentCommands,
    file_store: FakeFileStore,
) -> None:
    app = await _setup(api, seed_app)
    await _create_empty_document(api, app)
    for data in (b"one", b"two", b"three"):
        await _upload(api, app, data, "text/plain")
    assert len(file_store.objects) == 3
    _drain(queue)

    await api.delete(DOCUMENT_URL, headers=app.headers)
    await _run_cleanup(commands, queue)

    assert file_store.objects == {}


async def test_delete_collection_removes_stored_files(
    api: httpx.AsyncClient,
    seed_app: SeedApp,
    queue: InMemoryTaskQueue,
    commands: DocumentCommands,
    file_store: FakeFileStore,
    app_db: Database,
) -> None:
    app = await _setup(api, seed_app)
    await api.put(DOCUMENT_URL, json={"content": "# a"}, headers=app.headers)
    await api.put(f"{COLLECTION_URL}/documents/doc2", json={"content": "# b"}, headers=app.headers)
    keep = "/v1/namespaces/ns/collections/keep"
    await api.put(keep, json={}, headers=app.headers)
    assert (
        await api.put(f"{keep}/documents/k", json={"content": "k"}, headers=app.headers)
    ).status_code == 200
    _drain(queue)

    assert (await api.delete(COLLECTION_URL, headers=app.headers)).status_code == 204
    await _run_cleanup(commands, queue)

    assert list(file_store.objects.values()) == [b"k"]  # only the other collection's file stays
    assert await _rows(app_db, app, "SELECT 1 FROM storage_deletion") == []


async def test_file_cleanup_is_idempotent(
    api: httpx.AsyncClient,
    seed_app: SeedApp,
    queue: InMemoryTaskQueue,
    commands: DocumentCommands,
    file_store: FakeFileStore,
    app_db: Database,
) -> None:
    app = await _setup(api, seed_app)
    await api.put(DOCUMENT_URL, json={"content": "x"}, headers=app.headers)
    _drain(queue)
    await api.delete(DOCUMENT_URL, headers=app.headers)
    task = queue.pending[0]
    ns, deletion = uuid.UUID(task.args["namespace_id"]), uuid.UUID(task.args["storage_deletion_id"])

    first = await commands.delete_stored_files(ns, deletion)
    second = await commands.delete_stored_files(ns, deletion)

    assert (first, second) == (CleanupOutcome.DELETED, CleanupOutcome.ALREADY_DONE)
    assert file_store.objects == {}
    assert await _rows(app_db, app, "SELECT 1 FROM storage_deletion") == []


async def test_file_cleanup_failure_keeps_outbox_row_for_retry(
    api: httpx.AsyncClient,
    seed_app: SeedApp,
    queue: InMemoryTaskQueue,
    commands: DocumentCommands,
    file_store: FakeFileStore,
    app_db: Database,
) -> None:
    app = await _setup(api, seed_app)
    await api.put(DOCUMENT_URL, json={"content": "x"}, headers=app.headers)
    _drain(queue)
    await api.delete(DOCUMENT_URL, headers=app.headers)
    file_store.fail_on_delete = True

    outcomes = await _run_cleanup(commands, queue)

    assert outcomes == [CleanupOutcome.RETRY_LATER]
    (row,) = await _rows(
        app_db,
        app,
        "SELECT attempts, last_error, next_attempt_at > now() AS is_deferred FROM storage_deletion",
    )
    assert (row["attempts"], row["last_error"], row["is_deferred"]) == (1, "OSError", True)
    assert len(file_store.objects) == 1  # files still there until a retry succeeds

    file_store.fail_on_delete = False
    ns = await _namespace_id(app_db, app)
    (outbox,) = await _rows(app_db, app, "SELECT id FROM storage_deletion")
    retry = await commands.delete_stored_files(ns, uuid.UUID(str(outbox["id"])))

    assert retry is CleanupOutcome.DELETED
    assert file_store.objects == {}
    assert await _rows(app_db, app, "SELECT 1 FROM storage_deletion") == []


async def test_file_cleanup_in_other_namespace_context_deletes_nothing(
    api: httpx.AsyncClient,
    seed_app: SeedApp,
    queue: InMemoryTaskQueue,
    commands: DocumentCommands,
    file_store: FakeFileStore,
    app_db: Database,
) -> None:
    victim = await _setup(api, seed_app, "a")
    await api.put(DOCUMENT_URL, json={"content": "x"}, headers=victim.headers)
    _drain(queue)
    await api.delete(DOCUMENT_URL, headers=victim.headers)
    other = await seed_app("b")
    assert (await api.put("/v1/namespaces/ns", headers=other.headers)).status_code == 200
    other_ns = await _namespace_id(app_db, other)
    (outbox,) = await _rows(app_db, victim, "SELECT id FROM storage_deletion")

    outcome = await commands.delete_stored_files(other_ns, uuid.UUID(str(outbox["id"])))

    assert outcome is CleanupOutcome.ALREADY_DONE
    assert len(file_store.objects) == 1
    assert len(await _rows(app_db, victim, "SELECT 1 FROM storage_deletion")) == 1


FETCH_URL = f"{FILES_URL}/fetch"
SIGNED_URL = "https://files.example.com/a.md?X-Signature=sekret-token"


async def _fetch(
    api: httpx.AsyncClient, app: SeededApp, url: str = SIGNED_URL, route: str = FETCH_URL
) -> httpx.Response:
    return await api.post(route, json={"url": url}, headers=app.headers)


async def test_fetch_route_returns_fetch_queued_and_enqueues_fetch_once(
    api: httpx.AsyncClient, seed_app: SeedApp, queue: CommitProbingQueue
) -> None:
    app = await _setup(api, seed_app)
    await _create_empty_document(api, app)

    first = await _fetch(api, app)
    second = await _fetch(api, app)

    assert first.status_code == second.status_code == 200
    assert first.json() == {"document": "doc", "status": "pending", "outcome": "fetch_queued"}
    assert "sekret-token" not in first.text
    (task,) = queue.pending
    assert task.name == FETCH_FILE_TASK
    assert queue.committed_at_enqueue == [True, True]


async def test_fetch_route_http_url_returns_422_invalid_fetch_url(
    api: httpx.AsyncClient, seed_app: SeedApp, queue: CommitProbingQueue, app_db: Database
) -> None:
    app = await _setup(api, seed_app)
    await _create_empty_document(api, app)

    response = await _fetch(api, app, "http://files.example.com/a.md?X-Signature=sekret-token")

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_fetch_url"
    assert "sekret-token" not in response.text
    assert queue.pending == ()
    assert await _rows(app_db, app, "SELECT 1 FROM document_file") == []


async def test_fetch_route_private_ip_literal_returns_422(
    api: httpx.AsyncClient, seed_app: SeedApp, queue: CommitProbingQueue
) -> None:
    app = await _setup(api, seed_app)
    await _create_empty_document(api, app)

    response = await _fetch(api, app, "https://169.254.169.254/latest/meta-data")

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_fetch_url"
    assert queue.pending == ()


async def test_fetch_route_unknown_document_returns_404(
    api: httpx.AsyncClient, seed_app: SeedApp, queue: CommitProbingQueue
) -> None:
    app = await _setup(api, seed_app)

    response = await _fetch(api, app)

    assert response.status_code == 404
    assert response.json()["code"] == "document_not_found"
    assert queue.pending == ()


async def test_fetch_route_other_namespace_returns_404(
    api: httpx.AsyncClient, seed_app: SeedApp, queue: CommitProbingQueue, app_db: Database
) -> None:
    owner = await _setup(api, seed_app, "a")
    await _create_empty_document(api, owner)
    other = await _setup(api, seed_app, "b")

    response = await _fetch(api, other)

    assert response.status_code == 404
    assert response.json()["code"] == "document_not_found"
    assert queue.pending == ()
    assert await _rows(app_db, owner, "SELECT 1 FROM document_file") == []
    assert await _rows(app_db, other, "SELECT 1 FROM document") == []


async def test_fetch_route_requires_valid_api_key(api: httpx.AsyncClient) -> None:
    response = await api.post(
        FETCH_URL, json={"url": SIGNED_URL}, headers={"Authorization": "Bearer x"}
    )

    assert response.status_code == 401


async def test_fetch_route_in_purging_namespace_returns_404_without_writes(
    api: httpx.AsyncClient,
    seed_app: SeedApp,
    queue: CommitProbingQueue,
    app_db: Database,
) -> None:
    app = await _setup(api, seed_app)
    await _create_empty_document(api, app)
    async with app_db.unit_of_work(RlsContext(client_app_id=app.client_app_id)) as s:
        await s.execute(text("UPDATE namespace SET status = 'purging'"))

    response = await _fetch(api, app)

    assert response.status_code == 404
    assert queue.pending == ()
    assert await _rows(app_db, app, "SELECT 1 FROM document_file") == []


async def test_fetch_route_frozen_namespace_is_accepted(
    api: httpx.AsyncClient, seed_app: SeedApp, queue: CommitProbingQueue
) -> None:
    app = await _setup(api, seed_app)
    await _create_empty_document(api, app)
    assert (await api.post("/v1/namespaces/ns/freeze", headers=app.headers)).status_code == 200

    response = await _fetch(api, app)

    assert response.status_code == 200
    assert response.json()["outcome"] == "fetch_queued"
    assert len(queue.pending) == 1


async def test_fetch_route_rolled_back_request_enqueues_nothing(
    api_no_raise: httpx.AsyncClient,
    api: httpx.AsyncClient,
    seed_app: SeedApp,
    queue: CommitProbingQueue,
    app_db: Database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = await _setup(api, seed_app)
    await _create_empty_document(api, app)

    async def explode(*_args: object, **_kwargs: object) -> bool:
        msg = "boom"
        raise RuntimeError(msg)

    monkeypatch.setattr(DocumentRepo, "apply_changes", explode)

    response = await _fetch(api_no_raise, app)

    assert response.status_code == 500
    assert queue.pending == ()
    assert await _rows(app_db, app, "SELECT 1 FROM document_file") == []
