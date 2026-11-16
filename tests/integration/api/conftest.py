"""Real-DB API harness: the ASGI app wired to the non-owner runtime role."""

import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass

import httpx
import pytest
from fastapi import FastAPI
from pydantic import SecretStr

from qumind.api.app import create_app
from qumind.core.auth.keys import generate_key
from qumind.core.auth.service import AuthService
from qumind.core.config import TopicSettings
from qumind.core.db.session import Database
from qumind.core.documents.service import DocumentService
from qumind.core.ingestion.commands import DocumentCommands
from qumind.core.ingestion.reads import CollectionReads
from qumind.core.jobs.queue import InMemoryTaskQueue
from qumind.core.tenancy.commands import NamespaceCommands
from qumind.core.topics.service import TopicService
from tests.fakes.file_store import FakeFileStore
from tests.integration.conftest import DbUrls
from tests.integration.seeding import owner_engine, seed_api_key, seed_client_app
from tests.unit.api.conftest import make_settings

PEPPER = SecretStr("integration-pepper")

type SeedApp = Callable[[str], Awaitable[SeededApp]]


@dataclass(frozen=True, slots=True)
class SeededApp:
    client_app_id: uuid.UUID
    headers: dict[str, str]


@pytest.fixture
def seed_app(migrated_db: DbUrls) -> SeedApp:
    async def _seed(name: str) -> SeededApp:
        key = generate_key(PEPPER)
        async with owner_engine(migrated_db) as eng:
            app_id = await seed_client_app(eng, name)
            await seed_api_key(eng, app_id, key.key_hash)
        return SeededApp(app_id, {"Authorization": f"Bearer {key.raw}"})

    return _seed


MAX_DOCUMENT_BYTES = 200
MAX_FILE_BYTES = 300


@pytest.fixture
def queue() -> InMemoryTaskQueue:
    return InMemoryTaskQueue()


@pytest.fixture
def file_store() -> FakeFileStore:
    return FakeFileStore()


@pytest.fixture
def commands(
    app_db: Database, queue: InMemoryTaskQueue, file_store: FakeFileStore
) -> DocumentCommands:
    return DocumentCommands(
        app_db,
        DocumentService(
            topics=TopicService(TopicSettings()),
            max_document_bytes=MAX_DOCUMENT_BYTES,
            max_file_bytes=MAX_FILE_BYTES,
            file_store=file_store,
        ),
        queue,
    )


def _build_app(app_db: Database, commands: DocumentCommands) -> FastAPI:
    return create_app(
        make_settings(),
        auth=AuthService(app_db.control_plane_session, PEPPER),
        readiness=[],
        namespaces=NamespaceCommands(app_db),
        documents=commands,
        reads=CollectionReads(app_db),
    )


@pytest.fixture
async def api(app_db: Database, commands: DocumentCommands) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=_build_app(app_db, commands))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest.fixture
async def api_no_raise(
    app_db: Database, commands: DocumentCommands
) -> AsyncIterator[httpx.AsyncClient]:
    """Like ``api`` but unhandled server errors come back as 500 responses."""
    transport = httpx.ASGITransport(app=_build_app(app_db, commands), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
