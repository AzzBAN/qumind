# ruff: noqa: S608  # test SQL interpolates module constants only, never input
"""Index and fetch tasks through the real arq worker, Redis, and Postgres (plan P1-41, D28)."""

import asyncio
import uuid
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from typing import Any

import httpx
import pytest
from pydantic import SecretStr
from sqlalchemy import text
from structlog.testing import capture_logs

from qumind.core.config import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    ChunkingSettings,
    FetchSettings,
    ModelRole,
    SweepSettings,
)
from qumind.core.db.engine import create_engine
from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.documents.hashing import hash_text
from qumind.core.documents.repo import DocumentFileRepo, DocumentRepo
from qumind.core.documents.schemas import CollectionUpsert, DocumentUpsert
from qumind.core.documents.service import DocumentService
from qumind.core.documents.sources import ContentSources
from qumind.core.ingestion.chunker import StructureAwareChunker
from qumind.core.ingestion.service import IndexingService, IndexResult
from qumind.core.ingestion.source_fetch import SourceFetchService
from qumind.core.ingestion.tasks import INDEX_DOCUMENT_TASK, index_job_id, index_task_args
from qumind.core.jobs.arq_queue import ArqTaskQueue
from qumind.core.jobs.handlers import TaskHandlers
from qumind.core.jobs.sweeper import Sweeper, SweepRepo
from qumind.core.jobs.tasks import RetryDelays
from qumind.core.llm.embedder import Embedder
from qumind.core.llm.errors import ModelRequestRejected, ModelUnavailable
from qumind.core.llm.schemas import Embeddings
from qumind.core.llm.startup import PROBE_USAGE_EVENT
from qumind.core.llm.usage import UsageRecorder
from qumind.core.metering.service import MeteringService
from qumind.core.net import AddressPolicy
from qumind.core.runtime import verify_embedding_setup
from tests.fakes.fetcher import FakeFetcher
from tests.fakes.file_store import FakeFileStore
from tests.integration.jobs.harness import MAX_ATTEMPTS, Unused, run_burst
from tests.integration.seeding import (
    owner_engine,
    seed_client_app,
    seed_namespace,
    set_namespace_status,
)
from tests.integration.topic_stack import (
    gateway_for,
    indexing_server,
    role_models,
    topic_extractor,
)
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration

COLLECTION = "handbook"
DOC = "intro"
MARKDOWN = "# Fotosintesis\n\nTumbuhan mengubah cahaya menjadi energi.\n"
URL = "https://files.example.com/a.md"
HOURS_AGO_2 = "now() - interval '2 hours'"
DAYS_AGO_3 = "now() - interval '3 days'"


class CountingEmbedder:
    def __init__(self, inner: Embedder) -> None:
        self.inner = inner
        self.calls = 0
        self.fail_with: Exception | None = None

    async def embed(self, texts: list[str], *, recorder: UsageRecorder) -> Embeddings:
        self.calls += 1
        if self.fail_with is not None:
            raise self.fail_with
        return await self.inner.embed(texts, recorder=recorder)


class CountingIndexer:
    """Counts task runs; ``error`` makes every run fail like a deployment fault."""

    def __init__(self, inner: IndexingService) -> None:
        self.inner = inner
        self.runs = 0
        self.error: Exception | None = None

    async def index_document(
        self,
        namespace_id: uuid.UUID,
        document_id: uuid.UUID,
        expected_hash: str,
        *,
        is_final_attempt: bool = True,
    ) -> IndexResult:
        self.runs += 1
        if self.error is not None:
            raise self.error
        return await self.inner.index_document(
            namespace_id, document_id, expected_hash, is_final_attempt=is_final_attempt
        )


@dataclass
class World:
    app: uuid.UUID
    ns: uuid.UUID


class Stack:
    def __init__(
        self,
        db: Database,
        queue: ArqTaskQueue,
        redis_url: str,
        urls: DbUrls,
        world: World,
        client: httpx.AsyncClient,
    ) -> None:
        self.db, self.queue, self.redis_url, self.urls, self.world = (
            db,
            queue,
            redis_url,
            urls,
            world,
        )
        self.files = FakeFileStore()
        self.fetcher = FakeFetcher()
        self.server = indexing_server()
        gateway = gateway_for(client)
        self.embedder = CountingEmbedder(Embedder(gateway, dimensions=DEFAULT_EMBEDDING_DIMENSIONS))
        self.indexer = CountingIndexer(
            IndexingService(
                db=db,
                file_store=self.files,
                embedder=self.embedder,
                chunker=StructureAwareChunker(ChunkingSettings(), max_chunks=100),
                recorders=MeteringService(db, role_models(), "USD"),
                topic_extractor=topic_extractor(gateway),
            )
        )
        policy = AddressPolicy.from_settings(FetchSettings())
        self.documents = DocumentService(
            max_document_bytes=100_000,
            max_file_bytes=100_000,
            file_store=self.files,
            fetch_policy=policy,
        )
        self.fetches = SourceFetchService(
            db=db,
            fetcher=self.fetcher,
            sources=ContentSources(
                files=DocumentFileRepo(), file_store=self.files, url_policy=policy
            ),
            queue=queue,
            documents=DocumentRepo(),
        )
        self.sweeper = Sweeper(
            scan=SweepRepo(db),
            db=db,
            queue=queue,
            fetches=self.fetches,
            settings=SweepSettings(),
        )
        self.handlers = TaskHandlers(
            indexing=self.indexer,
            fetches=self.fetches,
            cleanup=Unused(),
            jobs=Unused(),
            sweeper=self.sweeper,
            max_attempts=MAX_ATTEMPTS,
            retry_delays=RetryDelays(base_s=0.0, max_s=0.0, jitter=lambda _: 0.0),
        )

    def ctx(self) -> RlsContext:
        return RlsContext(namespace_id=self.world.ns)

    async def put(self, content: str | None = MARKDOWN) -> uuid.UUID:
        body = {} if content is None else {"content": content}
        async with self.db.unit_of_work(self.ctx()) as s:
            await self.documents.upsert_collection(s, self.world.ns, COLLECTION, CollectionUpsert())
            result = await self.documents.upsert_document(
                s,
                self.world.app,
                self.world.ns,
                COLLECTION,
                DOC,
                DocumentUpsert.model_validate(body),
            )
        return result.document_id

    async def request_fetch(self) -> uuid.UUID:
        async with self.db.unit_of_work(self.ctx()) as s:
            result = await self.documents.request_fetch(
                s, self.world.app, self.world.ns, COLLECTION, DOC, URL
            )
        follow_up: Any = result.follow_up
        file_id: uuid.UUID = follow_up.file_id
        return file_id

    def index_args(self, doc: uuid.UUID, content: str = MARKDOWN) -> tuple[Mapping[str, str], str]:
        digest = hash_text(content)
        return index_task_args(self.world.ns, doc, digest), index_job_id(doc, digest)

    async def enqueue_index(self, doc: uuid.UUID, content: str = MARKDOWN) -> bool:
        args, job_id = self.index_args(doc, content)
        return await self.queue.enqueue(INDEX_DOCUMENT_TASK, args, job_id=job_id)

    async def run(self) -> None:
        await run_burst(self.redis_url, self.handlers)

    async def row(self, table: str = "document") -> dict[str, Any]:
        async with self.db.unit_of_work(self.ctx()) as s:
            res = await s.execute(text(f"SELECT * FROM {table} ORDER BY created_at DESC LIMIT 1"))
            return dict(res.mappings().one())

    async def scalar(self, sql: str) -> Any:
        async with self.db.unit_of_work(self.ctx()) as s:
            return (await s.execute(text(sql))).scalar_one()

    async def age(self, table: str, when: str, where: str = "true") -> None:
        async with owner_engine(self.urls) as eng, eng.begin() as conn:
            await conn.execute(
                text("SELECT set_config('app.namespace_id', :n, true)"), {"n": str(self.world.ns)}
            )
            await conn.execute(text(f"UPDATE {table} SET updated_at = {when} WHERE {where}"))


@pytest.fixture
async def http_client() -> AsyncIterator[httpx.AsyncClient]:
    server = indexing_server()
    async with server.client() as client:
        yield client


@pytest.fixture
async def world(migrated_db: DbUrls) -> World:
    async with owner_engine(migrated_db) as eng:
        app = await seed_client_app(eng, "worker-index-app")
        return World(app, await seed_namespace(eng, app, "ns"))


@pytest.fixture
async def stack(
    app_db: Database,
    queue: ArqTaskQueue,
    redis_url: str,
    migrated_db: DbUrls,
    world: World,
    http_client: httpx.AsyncClient,
) -> Stack:
    return Stack(app_db, queue, redis_url, migrated_db, world, http_client)


async def test_duplicate_index_enqueue_while_queued_or_running_is_dropped(stack: Stack) -> None:
    doc = await stack.put()

    accepted = await asyncio.gather(*(stack.enqueue_index(doc) for _ in range(6)))
    await stack.run()

    assert accepted.count(True) == 1
    assert stack.indexer.runs == 1
    assert (await stack.row())["status"] == "indexed"
    calls_for_one_run = stack.embedder.calls
    assert calls_for_one_run >= 1


async def test_index_reenqueue_after_failed_run_is_accepted(stack: Stack) -> None:
    doc = await stack.put()
    stack.indexer.error = ModelRequestRejected(ModelRole.EMBEDDER, status_code=401)
    assert await stack.enqueue_index(doc)

    await stack.run()
    accepted_again = await stack.enqueue_index(doc)
    stack.indexer.error = None
    await stack.run()

    assert accepted_again is True
    assert stack.indexer.runs == 2  # a rejected-401 run is not retried, then the re-queue ran
    assert (await stack.row())["status"] == "indexed"


async def test_index_task_retries_model_unavailable_then_marks_failed(stack: Stack) -> None:
    doc = await stack.put()
    stack.embedder.fail_with = ModelUnavailable(ModelRole.EMBEDDER, attempts=3)
    await stack.enqueue_index(doc)

    await stack.run()

    row = await stack.row()
    assert stack.indexer.runs == MAX_ATTEMPTS
    assert row["status"] == "failed"
    assert row["index_error"]["code"] == "model_unavailable"


async def test_index_task_namespace_purging_is_not_retried(stack: Stack, world: World) -> None:
    doc = await stack.put()
    async with owner_engine(stack.urls) as eng:
        await set_namespace_status(eng, world.app, world.ns, "purging")
    await stack.enqueue_index(doc)

    await stack.run()

    assert stack.indexer.runs == 1
    assert stack.embedder.calls == 0


async def test_sweeper_reenqueues_stale_pending_documents(stack: Stack) -> None:
    doc = await stack.put()  # pending with a content hash; its enqueue was "lost"
    await stack.age("document", HOURS_AGO_2)

    report = await stack.sweeper.sweep()
    await stack.run()

    assert report.pending_documents == 1
    assert stack.indexer.runs == 1
    assert (await stack.row())["id"] == doc
    assert (await stack.row())["status"] == "indexed"


async def test_sweeper_skips_recent_pending_documents(stack: Stack) -> None:
    await stack.put()

    report = await stack.sweeper.sweep()

    assert report.pending_documents == 0


async def test_sweeper_reenqueues_a_stale_pending_fetch_and_the_fetch_indexes(
    stack: Stack,
) -> None:
    await stack.put(None)
    await stack.request_fetch()
    await stack.age("document_file", HOURS_AGO_2)
    await stack.age("document", HOURS_AGO_2)

    report = await stack.sweeper.sweep()
    await stack.run()

    assert report.pending_documents == 1
    assert stack.fetcher.calls == [URL]
    assert (await stack.row())["status"] == "indexed"


async def test_sweeper_parks_a_fetch_pending_past_the_expiry_age(stack: Stack) -> None:
    await stack.put(None)
    await stack.request_fetch()
    await stack.age("document_file", DAYS_AGO_3)
    await stack.age("document", DAYS_AGO_3)

    report = await stack.sweeper.sweep()

    row = await stack.row()
    assert (report.pending_documents, report.expired_fetches) == (0, 1)
    assert stack.fetcher.calls == []
    assert row["status"] == "failed"
    assert row["index_error"]["data"] == {"reason": "expired"}


async def test_document_without_content_is_not_swept(stack: Stack) -> None:
    await stack.put(None)
    await stack.age("document", HOURS_AGO_2)

    report = await stack.sweeper.sweep()

    assert (report.pending_documents, report.expired_fetches) == (0, 0)


async def test_startup_probe_logs_usage_without_usage_event_row(
    app_db: Database, migrated_db: DbUrls, http_client: httpx.AsyncClient
) -> None:
    embedder = Embedder(gateway_for(http_client), dimensions=DEFAULT_EMBEDDING_DIMENSIONS)

    with capture_logs() as logs:
        await verify_embedding_setup(app_db, embedder)

    probes = [entry for entry in logs if entry["event"] == PROBE_USAGE_EVENT]
    assert len(probes) == 1
    assert probes[0]["role"] == ModelRole.EMBEDDER.value
    engine = create_engine(SecretStr(migrated_db.superuser), pool_size=1)
    try:
        async with engine.connect() as conn:  # superuser: not subject to RLS
            events = (await conn.execute(text("SELECT count(*) FROM usage_event"))).scalar_one()
    finally:
        await engine.dispose()
    assert events == 0
