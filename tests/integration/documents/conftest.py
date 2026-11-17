"""Fixtures for the fetch-source integration tests (plan P1-30e)."""

import pytest

from qumind.core.config import FetchSettings, TopicSettings
from qumind.core.db.session import Database
from qumind.core.documents.deletion import DocumentDeletion
from qumind.core.documents.repo import DocumentFileRepo, DocumentRepo
from qumind.core.documents.service import DocumentService
from qumind.core.documents.sources import ContentSources
from qumind.core.ingestion.commands import DocumentCommands
from qumind.core.ingestion.source_fetch import SourceFetchService
from qumind.core.jobs.queue import InMemoryTaskQueue
from qumind.core.net import AddressPolicy
from qumind.core.topics.service import TopicService
from tests.fakes.fetcher import FakeFetcher
from tests.fakes.file_store import FakeFileStore
from tests.integration.documents.fetch_rig import MAX_BYTES, FetchRig, World
from tests.integration.seeding import owner_engine, seed_client_app, seed_namespace
from tests.support.postgres import DbUrls


@pytest.fixture
async def fetch_world(migrated_db: DbUrls) -> World:
    async with owner_engine(migrated_db) as eng:
        app = await seed_client_app(eng, "fetch-app")
        return World(
            app=app,
            ns_a=await seed_namespace(eng, app, "a"),
            ns_b=await seed_namespace(eng, app, "b"),
        )


@pytest.fixture
async def fetch_rig(app_db: Database, fetch_world: World, migrated_db: DbUrls) -> FetchRig:
    store = FakeFileStore()
    fetcher = FakeFetcher()
    queue = InMemoryTaskQueue()
    policy = AddressPolicy.from_settings(FetchSettings())
    documents = DocumentService(
        max_document_bytes=MAX_BYTES,
        max_file_bytes=MAX_BYTES,
        file_store=store,
        fetch_policy=policy,
    )
    deletion = DocumentDeletion(file_store=store, topics=TopicService(TopicSettings()))
    sources = ContentSources(files=DocumentFileRepo(), file_store=store, url_policy=policy)
    return FetchRig(
        db=app_db,
        world=fetch_world,
        store=store,
        fetcher=fetcher,
        queue=queue,
        documents=documents,
        deletion=deletion,
        commands=DocumentCommands(app_db, documents, queue, deletion=deletion),
        fetch=SourceFetchService(
            db=app_db, fetcher=fetcher, sources=sources, queue=queue, documents=DocumentRepo()
        ),
        superuser_url=migrated_db.superuser,
    )
