"""Collection and document routes through the real DB as the non-owner runtime role (P1-28)."""

import asyncio
import uuid
from collections.abc import Mapping

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import text
from structlog.testing import capture_logs

from qumind.api.app import create_app
from qumind.core.auth.service import AuthService
from qumind.core.config import FetchSettings, TopicSettings
from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.documents.deletion import DocumentDeletion
from qumind.core.documents.repo import ChunkRepo
from qumind.core.documents.schemas import NewChunk
from qumind.core.documents.service import DocumentService
from qumind.core.documents.tasks import DELETE_STORED_FILES_TASK
from qumind.core.errors import QueueUnavailable
from qumind.core.ingestion.commands import DocumentCommands
from qumind.core.ingestion.reads import CollectionReads
from qumind.core.ingestion.tasks import FETCH_FILE_TASK, INDEX_DOCUMENT_TASK, index_job_id
from qumind.core.jobs.queue import InMemoryTaskQueue
from qumind.core.net import AddressPolicy
from qumind.core.tenancy.commands import NamespaceCommands
from qumind.core.topics.service import TopicService
from tests.fakes.file_store import FakeFileStore
from tests.integration.api.conftest import (
    MAX_DOCUMENT_BYTES,
    MAX_FILE_BYTES,
    PEPPER,
    SeedApp,
    SeededApp,
    job_wiring,
    retrieval_wiring,
    similarity_wiring,
)
from tests.unit.api.conftest import make_settings

pytestmark = pytest.mark.integration

COLLECTION_URL = "/v1/namespaces/ns/collections/col"
DOCUMENT_URL = f"{COLLECTION_URL}/documents/doc"
EMBEDDING_MODEL = "test-embedder"
VECTOR_DIMENSIONS = 1024


async def _setup(api: httpx.AsyncClient, seed_app: SeedApp, name: str = "a") -> SeededApp:
    app = await seed_app(name)
    assert (await api.put("/v1/namespaces/ns", headers=app.headers)).status_code == 200
    assert (await api.put(COLLECTION_URL, json={}, headers=app.headers)).status_code == 200
    return app


async def _namespace_id(db: Database, app: SeededApp) -> uuid.UUID:
    async with db.unit_of_work(RlsContext(client_app_id=app.client_app_id)) as s:
        found = (await s.execute(text("SELECT id FROM namespace"))).scalar_one()
    assert isinstance(found, uuid.UUID)
    return found


async def _rows(
    db: Database, app: SeededApp, sql: str, params: Mapping[str, object] | None = None
) -> list[Mapping[str, object]]:
    ns = await _namespace_id(db, app)
    async with db.unit_of_work(RlsContext(namespace_id=ns)) as s:
        result = await s.execute(text(sql), dict(params or {}))
        return [dict(r) for r in result.mappings().all()]


class CommitProbingQueue(InMemoryTaskQueue):
    """Records, at enqueue time and from a separate connection, whether the row is committed."""

    def __init__(self, db: Database) -> None:
        super().__init__()
        self._db = db
        self.committed_at_enqueue: list[bool] = []

    async def enqueue(
        self, name: str, args: Mapping[str, str], *, job_id: str | None = None
    ) -> bool:
        ns = uuid.UUID(args["namespace_id"])
        params: dict[str, object]
        if name == DELETE_STORED_FILES_TASK:
            sql = "SELECT 1 FROM storage_deletion WHERE id = :k"
            params = {"k": uuid.UUID(args["storage_deletion_id"])}
        elif name == FETCH_FILE_TASK:
            sql = "SELECT 1 FROM document_file WHERE id = :k AND status = 'pending'"
            params = {"k": uuid.UUID(args["file_id"])}
        else:
            # The document row may already be committed by an earlier request, so also require
            # the exact version being indexed to be visible from this separate connection.
            sql = "SELECT 1 FROM document WHERE id = :k AND content_hash = :h"
            params = {"k": uuid.UUID(args["document_id"]), "h": args["expected_hash"]}
        async with self._db.unit_of_work(RlsContext(namespace_id=ns)) as s:
            found = (await s.execute(text(sql), params)).first()
        self.committed_at_enqueue.append(found is not None)
        return await super().enqueue(name, args, job_id=job_id)


@pytest.fixture
def queue(app_db: Database) -> CommitProbingQueue:
    return CommitProbingQueue(app_db)


def _drain(queue: InMemoryTaskQueue) -> None:
    while (task := queue.take()) is not None:
        queue.complete(task)


async def test_put_collection_is_idempotent_and_returns_fields(
    api: httpx.AsyncClient, seed_app: SeedApp
) -> None:
    app = await _setup(api, seed_app)

    first = await api.put(COLLECTION_URL, json={"title": "Handbook"}, headers=app.headers)
    second = await api.put(COLLECTION_URL, json={}, headers=app.headers)

    assert first.status_code == second.status_code == 200
    assert first.json()["collection"] == "col"
    assert first.json()["title"] == "Handbook"
    assert second.json()["title"] == "Handbook"  # omitted leaves it unchanged


async def test_put_collection_null_title_clears_title(
    api: httpx.AsyncClient, seed_app: SeedApp
) -> None:
    app = await _setup(api, seed_app)
    await api.put(COLLECTION_URL, json={"title": "Handbook"}, headers=app.headers)

    response = await api.put(COLLECTION_URL, json={"title": None}, headers=app.headers)

    assert response.json()["title"] is None


async def test_put_document_enqueues_index_once(
    api: httpx.AsyncClient, seed_app: SeedApp, queue: InMemoryTaskQueue, app_db: Database
) -> None:
    app = await _setup(api, seed_app)

    first = await api.put(DOCUMENT_URL, json={"content": "# Hello"}, headers=app.headers)
    second = await api.put(DOCUMENT_URL, json={"content": "# Hello"}, headers=app.headers)

    assert first.status_code == second.status_code == 200
    assert first.json() == {"document": "doc", "status": "pending", "outcome": "created"}
    assert second.json()["outcome"] == "reindex_queued"  # still not indexed (D16)
    (task,) = queue.pending
    (row,) = await _rows(app_db, app, "SELECT id, content_hash FROM document")
    assert task.name == INDEX_DOCUMENT_TASK
    assert task.job_id == index_job_id(uuid.UUID(str(row["id"])), str(row["content_hash"]))
    assert task.args["expected_hash"] == row["content_hash"]


async def test_put_document_stores_inline_content_once(
    api: httpx.AsyncClient, seed_app: SeedApp, file_store: FakeFileStore
) -> None:
    app = await _setup(api, seed_app)

    await api.put(DOCUMENT_URL, json={"content": "# Hello"}, headers=app.headers)

    assert list(file_store.objects.values()) == [b"# Hello"]


async def test_put_unchanged_document_returns_unchanged(
    api: httpx.AsyncClient, seed_app: SeedApp, queue: InMemoryTaskQueue, app_db: Database
) -> None:
    app = await _setup(api, seed_app)
    await api.put(DOCUMENT_URL, json={"content": "# Hello"}, headers=app.headers)
    ns = await _namespace_id(app_db, app)
    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as s:
        await s.execute(
            text("UPDATE document SET indexed_content_hash = content_hash, status = 'indexed'")
        )
    _drain(queue)

    response = await api.put(DOCUMENT_URL, json={"content": "# Hello"}, headers=app.headers)

    assert response.json() == {"document": "doc", "status": "indexed", "outcome": "unchanged"}
    assert queue.pending == ()


async def test_put_failed_document_with_same_content_reenqueues_and_returns_reindex_queued(
    api: httpx.AsyncClient, seed_app: SeedApp, queue: InMemoryTaskQueue, app_db: Database
) -> None:
    app = await _setup(api, seed_app)
    await api.put(DOCUMENT_URL, json={"content": "# Hello"}, headers=app.headers)
    ns = await _namespace_id(app_db, app)
    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as s:
        await s.execute(
            text("UPDATE document SET status = 'failed', index_error = jsonb_build_object('c', 1)")
        )
    _drain(queue)

    response = await api.put(DOCUMENT_URL, json={"content": "# Hello"}, headers=app.headers)

    assert response.json() == {"document": "doc", "status": "pending", "outcome": "reindex_queued"}
    assert len(queue.pending) == 1


async def test_put_document_null_title_clears_title(
    api: httpx.AsyncClient, seed_app: SeedApp, app_db: Database
) -> None:
    app = await _setup(api, seed_app)
    await api.put(DOCUMENT_URL, json={"content": "x", "title": "T"}, headers=app.headers)

    response = await api.put(DOCUMENT_URL, json={"title": None}, headers=app.headers)

    (row,) = await _rows(app_db, app, "SELECT title FROM document")
    assert response.status_code == 200
    assert row["title"] is None


@pytest.mark.parametrize("field", ["path", "metadata", "content"])
async def test_put_document_null_path_metadata_or_content_returns_422(
    api: httpx.AsyncClient, seed_app: SeedApp, field: str
) -> None:
    app = await _setup(api, seed_app)

    response = await api.put(DOCUMENT_URL, json={field: None}, headers=app.headers)

    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"


async def test_put_document_unknown_content_type_returns_422(
    api: httpx.AsyncClient, seed_app: SeedApp
) -> None:
    app = await _setup(api, seed_app)

    response = await api.put(
        DOCUMENT_URL, json={"content": "x", "content_type": "application/pdf"}, headers=app.headers
    )

    assert response.status_code == 422


async def test_put_document_over_size_limit_returns_413_and_stores_nothing(
    api: httpx.AsyncClient, seed_app: SeedApp, queue: InMemoryTaskQueue, file_store: FakeFileStore
) -> None:
    app = await _setup(api, seed_app)

    response = await api.put(
        DOCUMENT_URL, json={"content": "x" * (MAX_DOCUMENT_BYTES + 1)}, headers=app.headers
    )

    assert response.status_code == 413
    assert response.json()["code"] == "document_too_large"
    assert queue.pending == ()
    assert file_store.objects == {}


async def test_put_document_in_missing_collection_returns_404(
    api: httpx.AsyncClient, seed_app: SeedApp
) -> None:
    app = await seed_app("a")
    await api.put("/v1/namespaces/ns", headers=app.headers)

    response = await api.put(DOCUMENT_URL, json={"content": "x"}, headers=app.headers)

    assert response.status_code == 404
    assert response.json()["code"] == "collection_not_found"


async def test_document_in_other_namespace_returns_404(
    api: httpx.AsyncClient, seed_app: SeedApp, queue: InMemoryTaskQueue
) -> None:
    await _setup(api, seed_app, "a")
    other = await seed_app("b")

    put = await api.put(DOCUMENT_URL, json={"content": "x"}, headers=other.headers)
    delete = await api.delete(DOCUMENT_URL, headers=other.headers)
    put_col = await api.put(COLLECTION_URL, json={}, headers=other.headers)
    delete_col = await api.delete(COLLECTION_URL, headers=other.headers)

    for response in (put, delete, put_col, delete_col):
        assert response.status_code == 404
        assert response.json()["code"] == "namespace_not_found"
    assert queue.pending == ()


async def test_ingestion_requires_valid_api_key(api: httpx.AsyncClient) -> None:
    response = await api.put(DOCUMENT_URL, json={"content": "x"}, headers={"Authorization": "x"})

    assert response.status_code == 401
    assert response.json()["code"] == "invalid_api_key"


async def test_frozen_namespace_still_accepts_ingestion(
    api: httpx.AsyncClient, seed_app: SeedApp
) -> None:
    app = await _setup(api, seed_app)
    await api.post("/v1/namespaces/ns/freeze", headers=app.headers)

    response = await api.put(DOCUMENT_URL, json={"content": "x"}, headers=app.headers)

    assert response.status_code == 200


async def test_delete_document_hard_deletes_chunks(
    api: httpx.AsyncClient, seed_app: SeedApp, app_db: Database
) -> None:
    app = await _setup(api, seed_app)
    await api.put(DOCUMENT_URL, json={"content": "x"}, headers=app.headers)
    ns = await _namespace_id(app_db, app)
    (doc,) = await _rows(app_db, app, "SELECT id, collection_id, content_hash FROM document")
    chunk = NewChunk(
        ordinal=0,
        text="t",
        token_count=1,
        heading_trail=(),
        document_path=(),
        page_start=None,
        page_end=None,
        embedding=(0.5,) * VECTOR_DIMENSIONS,
    )
    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as s:
        await ChunkRepo().insert_version(
            s,
            ns,
            collection_id=uuid.UUID(str(doc["collection_id"])),
            document_id=uuid.UUID(str(doc["id"])),
            content_hash=str(doc["content_hash"]),
            embedding_model=EMBEDDING_MODEL,
            chunks=[chunk],
        )

    response = await api.delete(DOCUMENT_URL, headers=app.headers)

    assert response.status_code == 204
    assert await _rows(app_db, app, "SELECT 1 FROM chunk") == []
    assert await _rows(app_db, app, "SELECT 1 FROM document") == []
    assert await _rows(app_db, app, "SELECT 1 FROM document_file") == []


async def test_delete_missing_document_returns_404(
    api: httpx.AsyncClient, seed_app: SeedApp
) -> None:
    app = await _setup(api, seed_app)

    response = await api.delete(DOCUMENT_URL, headers=app.headers)

    assert response.status_code == 404
    assert response.json()["code"] == "document_not_found"


async def test_delete_document_enqueues_file_cleanup_after_commit(
    api: httpx.AsyncClient, seed_app: SeedApp, queue: CommitProbingQueue, app_db: Database
) -> None:
    app = await _setup(api, seed_app)
    await api.put(DOCUMENT_URL, json={"content": "x"}, headers=app.headers)
    assert queue.committed_at_enqueue == [True]  # the index enqueue saw the committed document
    _drain(queue)
    queue.committed_at_enqueue.clear()

    response = await api.delete(DOCUMENT_URL, headers=app.headers)

    assert response.status_code == 204
    assert queue.committed_at_enqueue == [True]
    (task,) = queue.pending
    (outbox,) = await _rows(app_db, app, "SELECT id FROM storage_deletion")
    assert task.name == DELETE_STORED_FILES_TASK
    assert task.args["storage_deletion_id"] == str(outbox["id"])


async def test_delete_collection_cascades_and_enqueues_file_cleanup(
    api: httpx.AsyncClient, seed_app: SeedApp, queue: InMemoryTaskQueue, app_db: Database
) -> None:
    app = await _setup(api, seed_app)
    await api.put(DOCUMENT_URL, json={"content": "x"}, headers=app.headers)
    _drain(queue)

    response = await api.delete(COLLECTION_URL, headers=app.headers)

    assert response.status_code == 204
    assert await _rows(app_db, app, "SELECT 1 FROM document") == []
    assert await _rows(app_db, app, "SELECT 1 FROM collection") == []
    (task,) = queue.pending
    assert task.name == DELETE_STORED_FILES_TASK


async def test_delete_missing_collection_returns_404(
    api: httpx.AsyncClient, seed_app: SeedApp
) -> None:
    app = await seed_app("a")
    await api.put("/v1/namespaces/ns", headers=app.headers)

    response = await api.delete(COLLECTION_URL, headers=app.headers)

    assert response.status_code == 404
    assert response.json()["code"] == "collection_not_found"


async def test_put_document_rolled_back_request_enqueues_nothing(
    api_no_raise: httpx.AsyncClient,
    api: httpx.AsyncClient,
    seed_app: SeedApp,
    queue: InMemoryTaskQueue,
    file_store: FakeFileStore,
    app_db: Database,
) -> None:
    app = await _setup(api, seed_app)
    file_store.fail_on_put = True

    response = await api_no_raise.put(DOCUMENT_URL, json={"content": "x"}, headers=app.headers)

    assert response.status_code == 500
    assert queue.pending == ()
    assert await _rows(app_db, app, "SELECT 1 FROM document") == []


async def test_put_document_in_purging_namespace_returns_404(
    api: httpx.AsyncClient, seed_app: SeedApp, app_db: Database
) -> None:
    app = await _setup(api, seed_app)
    async with app_db.unit_of_work(RlsContext(client_app_id=app.client_app_id)) as s:
        await s.execute(text("UPDATE namespace SET status = 'purging'"))

    response = await api.put(DOCUMENT_URL, json={"content": "x"}, headers=app.headers)

    assert response.status_code == 404


async def test_concurrent_puts_for_pending_document_enqueue_one_index_task(
    api: httpx.AsyncClient, seed_app: SeedApp, queue: InMemoryTaskQueue
) -> None:
    app = await _setup(api, seed_app)

    responses = await asyncio.gather(
        *(api.put(DOCUMENT_URL, json={"content": "same"}, headers=app.headers) for _ in range(4))
    )

    assert {r.status_code for r in responses} == {200}
    assert len(queue.pending) == 1


class FailingQueue(InMemoryTaskQueue):
    async def enqueue(
        self, name: str, args: Mapping[str, str], *, job_id: str | None = None
    ) -> bool:
        raise QueueUnavailable("redis down")


@pytest.fixture
def failing_queue() -> FailingQueue:
    return FailingQueue()


async def test_enqueue_failure_after_commit_keeps_data_and_logs_without_content(
    app_db: Database, seed_app: SeedApp, file_store: FakeFileStore, failing_queue: FailingQueue
) -> None:
    secret_text = "SECRET-DOCUMENT-TEXT"  # noqa: S105  # fixture text, not a credential
    app = await seed_app("a")
    commands = DocumentCommands(
        app_db,
        DocumentService(
            max_document_bytes=MAX_DOCUMENT_BYTES,
            max_file_bytes=MAX_FILE_BYTES,
            file_store=file_store,
            fetch_policy=AddressPolicy.from_settings(FetchSettings()),
        ),
        failing_queue,
        deletion=DocumentDeletion(file_store=file_store, topics=TopicService(TopicSettings())),
    )
    transport = httpx.ASGITransport(app=_app_with(app_db, commands))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.put("/v1/namespaces/ns", headers=app.headers)).status_code == 200
        assert (await client.put(COLLECTION_URL, json={}, headers=app.headers)).status_code == 200
        with capture_logs() as logs:
            put = await client.put(DOCUMENT_URL, json={"content": secret_text}, headers=app.headers)
            assert put.status_code == 200
            assert len(await _rows(app_db, app, "SELECT 1 FROM document")) == 1
            deleted = await client.delete(DOCUMENT_URL, headers=app.headers)

    assert deleted.status_code == 204
    assert await _rows(app_db, app, "SELECT 1 FROM document") == []
    failures = [entry for entry in logs if entry["event"] == "enqueue_failed"]
    assert {entry["task"] for entry in failures} == {INDEX_DOCUMENT_TASK, DELETE_STORED_FILES_TASK}
    assert secret_text not in repr(logs)


def _app_with(app_db: Database, commands: DocumentCommands) -> FastAPI:
    queue = InMemoryTaskQueue()
    jobs, registry = job_wiring(app_db, queue)
    return create_app(
        make_settings(),
        auth=AuthService(app_db.control_plane_session, PEPPER),
        readiness=[],
        namespaces=NamespaceCommands(app_db, queue=queue),
        documents=commands,
        reads=CollectionReads(app_db),
        jobs=jobs,
        retrievals=retrieval_wiring(app_db),
        similarity=similarity_wiring(app_db),
        pipelines=registry,
    )
