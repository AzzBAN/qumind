"""Evidence for the D17 write fence: a real race, and every namespaced insert path (spec §6.13)."""

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import cast
from unittest.mock import MagicMock

import pytest
from sqlalchemy import text

from qumind.core.config import (
    FetchSettings,
    ModelRole,
    ModelRoleSettings,
    PurgeSettings,
)
from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.documents.deletion import DocumentDeletion
from qumind.core.documents.namespace_files import NamespaceFileRemover
from qumind.core.documents.repo import DocumentFileRepo, DocumentRepo
from qumind.core.documents.schemas import CollectionUpsert, DocumentUpsert
from qumind.core.documents.service import DocumentService
from qumind.core.documents.sources import ContentSources
from qumind.core.ingestion.service import IndexingService, _Built
from qumind.core.ingestion.source_fetch import SourceFetchService
from qumind.core.jobs.pipeline import PipelineContext
from qumind.core.jobs.queue import InMemoryTaskQueue
from qumind.core.jobs.registry import PipelineRegistry
from qumind.core.jobs.service import JobService
from qumind.core.jobs.webhooks import WebhookScheduler
from qumind.core.llm.schemas import Embeddings
from qumind.core.metering.schemas import IndexingUsage
from qumind.core.metering.service import MeteringService
from qumind.core.net import AddressPolicy
from qumind.core.tenancy.commands import NamespaceCommands
from qumind.core.tenancy.errors import NamespacePurging
from qumind.core.tenancy.purge import PurgeService
from qumind.core.tenancy.schemas import NamespaceRead
from qumind.core.tenancy.service import NamespaceService, acquire_write_fence
from qumind.core.topics.schemas import EmbeddedTopics
from qumind.core.usage_types import AttemptOutcome, ModelCallUsage, ModelOperation
from tests.fakes.echo_pipeline import ECHO_PIPELINE
from tests.fakes.fetcher import FakeFetcher
from tests.fakes.file_store import FakeFileStore
from tests.integration.jobs.harness import Unused
from tests.integration.seeding import (
    owner_engine,
    seed_client_app,
    seed_namespace,
    set_namespace_status,
)
from tests.integration.tenancy.purge_rig import (
    count_all,
    count_rows,
    namespace_exists,
    seed_every_table,
    wait_for_lock_waiters,
)
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration

KEY = "fenced"
MAX_BYTES = 100_000
RACE_COLLECTION = "race"


@dataclass(frozen=True, slots=True)
class World:
    app: uuid.UUID
    ns: uuid.UUID
    job: uuid.UUID
    snapshot: NamespaceRead  # what an API request resolved before the purge began (active)


@pytest.fixture
async def world(migrated_db: DbUrls, app_db: Database) -> World:
    async with owner_engine(migrated_db) as eng:
        app = await seed_client_app(eng, "fence")
        ns = await seed_namespace(eng, app, KEY)
    job = await seed_every_table(migrated_db, app, ns)
    async with app_db.unit_of_work(RlsContext(client_app_id=app)) as session:
        snapshot = await NamespaceService().get_by_external_key(session, app, KEY)
    return World(app, ns, job, snapshot)


async def _flip_to_purging(urls: DbUrls, world: World) -> None:
    async with owner_engine(urls) as eng:
        await set_namespace_status(eng, world.app, world.ns, "purging")


async def test_purge_waits_for_a_fenced_writer_and_then_deletes_its_row(
    migrated_db: DbUrls, app_db: Database, admin_db: Database, world: World
) -> None:
    holding, release = asyncio.Event(), asyncio.Event()

    async def writer() -> None:
        async with app_db.unit_of_work(RlsContext(namespace_id=world.ns)) as session:
            await acquire_write_fence(session, world.ns)  # on an ACTIVE namespace
            await session.execute(
                text("INSERT INTO collection (namespace_id, external_key) VALUES (:n, :k)"),
                {"n": world.ns, "k": RACE_COLLECTION},
            )
            holding.set()
            await release.wait()

    queue = InMemoryTaskQueue()
    writing = asyncio.create_task(writer())
    await holding.wait()
    purging = asyncio.create_task(NamespaceCommands(app_db, queue=queue).purge(world.app, KEY))
    try:
        await wait_for_lock_waiters(migrated_db, 1)
        assert not purging.done()  # the flip waits on the writer's FOR SHARE lock
    finally:
        release.set()
    await writing
    await purging

    assert await count_rows(migrated_db, world.ns, "collection") == 2  # seeded + writer's
    service = PurgeService(
        db=admin_db,
        files=NamespaceFileRemover(FakeFileStore()),
        settings=PurgeSettings(),
        job_timeout_s=900.0,
        lease_grace_s=60.0,
    )
    await service.purge(world.app, world.ns)
    assert set((await count_all(migrated_db, world.ns)).values()) == {0}
    assert not await namespace_exists(migrated_db, world.app, world.ns)


# Every namespaced insert path -----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Paths:
    """Services under test, built on the app role with fakes only at the network edge."""

    db: Database
    world: World
    documents: DocumentService
    deletion: DocumentDeletion
    fetch: SourceFetchService
    indexing: IndexingService
    metering: MeteringService
    jobs: JobService

    async def upsert_collection(self) -> None:
        ctx = RlsContext(namespace_id=self.world.ns)
        async with self.db.unit_of_work(ctx) as s:
            await self.documents.upsert_collection(s, self.world.ns, "new", CollectionUpsert())

    async def upsert_document(self) -> None:
        ctx = RlsContext(namespace_id=self.world.ns)
        async with self.db.unit_of_work(ctx) as s:
            await self.documents.upsert_document(
                s, self.world.app, self.world.ns, "c", "new", DocumentUpsert(content="# x\n\ny\n")
            )

    async def fetch_file(self) -> None:
        await self.fetch.fetch_source(self.world.ns, uuid.uuid4())

    async def index_plan(self) -> None:
        await self.indexing.index_document(self.world.ns, uuid.uuid4(), "h")

    async def index_swap(self) -> None:
        built = _Built(
            chunks=(),
            embeddings=Embeddings(model="m", vectors=()),
            topics=EmbeddedTopics(embedding_model="m", topics=()),
        )
        await self.indexing._swap(self.world.ns, uuid.uuid4(), "h", built)

    async def record_usage(self) -> None:
        usage = ModelCallUsage(
            call_id=uuid.uuid4(),
            role=ModelRole.EMBEDDER,
            model="emb",
            operation=ModelOperation.EMBED,
            attempt=1,
            outcome=AttemptOutcome.SUCCEEDED,
            input_tokens=1,
            output_tokens=0,
            duration_ms=1,
            status_code=200,
            has_server_usage=True,
        )
        source = IndexingUsage(
            namespace_id=self.world.ns,
            document_id=uuid.uuid4(),
            document_key="d",
            collection_key="c",
        )
        await self.metering.recorder_for(source).record(usage)

    async def submit_job(self) -> None:
        await self.jobs.submit(
            self.world.snapshot,
            pipeline="echo",
            idempotency_key="fresh",
            job_input={"collection_ids": [str(uuid.uuid4())], "embedding_model": "m"},
        )

    async def schedule_webhook(self) -> None:
        await self.jobs.succeed(self.world.ns, self.world.job, {}, expected_attempts=0)

    async def delete_document(self) -> None:
        ctx = RlsContext(namespace_id=self.world.ns)
        async with self.db.unit_of_work(ctx) as s:
            await self.deletion.delete_document(s, self.world.app, self.world.ns, "c", "d")

    async def delete_collection(self) -> None:
        ctx = RlsContext(namespace_id=self.world.ns)
        async with self.db.unit_of_work(ctx) as s:
            await self.deletion.delete_collection(s, self.world.app, self.world.ns, "c")


@pytest.fixture
def paths(app_db: Database, world: World) -> Paths:
    store = FakeFileStore()
    policy = AddressPolicy.from_settings(FetchSettings())
    documents = DocumentService(
        max_document_bytes=MAX_BYTES,
        max_file_bytes=MAX_BYTES,
        file_store=store,
        fetch_policy=policy,
    )
    registry = PipelineRegistry()
    registry.register(ECHO_PIPELINE)
    metering = MeteringService(
        app_db,
        {ModelRole.EMBEDDER: ModelRoleSettings(base_url="http://e.local/v1", model="emb")},
        "USD",
    )
    return Paths(
        db=app_db,
        world=world,
        documents=documents,
        deletion=DocumentDeletion(file_store=store, topics=Unused()),
        fetch=SourceFetchService(
            db=app_db,
            fetcher=FakeFetcher(),
            sources=ContentSources(files=DocumentFileRepo(), file_store=store, url_policy=policy),
            queue=InMemoryTaskQueue(),
            documents=DocumentRepo(),
        ),
        indexing=IndexingService(
            db=app_db,
            file_store=store,
            embedder=Unused(),
            chunker=Unused(),
            recorders=metering,
            topic_extractor=Unused(),
        ),
        metering=metering,
        jobs=JobService(
            app_db,
            registry,
            context_factory=lambda _ns: cast(PipelineContext, MagicMock()),
            webhooks=WebhookScheduler(),
        ),
    )


type Path = Callable[[Paths], Awaitable[None]]

# Metering swallows ``NamespacePurging`` on purpose (the model call already happened, D17), so
# it is the one path that is checked for "writes nothing" without an exception.
_RAISING: dict[str, Path] = {
    "collection_upsert": Paths.upsert_collection,
    "document_upsert": Paths.upsert_document,
    "fetch": Paths.fetch_file,
    "indexing_plan": Paths.index_plan,
    "indexing_swap": Paths.index_swap,
    "job_submit": Paths.submit_job,
    "webhook_schedule": Paths.schedule_webhook,
    "storage_deletion_document": Paths.delete_document,
    "storage_deletion_collection": Paths.delete_collection,
}


@pytest.mark.parametrize("path", _RAISING.values(), ids=_RAISING.keys())
async def test_write_path_on_a_purging_namespace_raises_and_writes_nothing(
    migrated_db: DbUrls, paths: Paths, world: World, path: Path
) -> None:
    await _flip_to_purging(migrated_db, world)
    before = await count_all(migrated_db, world.ns)

    with pytest.raises(NamespacePurging):
        await path(paths)

    assert await count_all(migrated_db, world.ns) == before


async def test_usage_record_on_a_purging_namespace_is_dropped_and_writes_nothing(
    migrated_db: DbUrls, paths: Paths, world: World
) -> None:
    await _flip_to_purging(migrated_db, world)
    before = await count_all(migrated_db, world.ns)

    await paths.record_usage()

    assert await count_all(migrated_db, world.ns) == before
