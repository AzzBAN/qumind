"""Real-DB API harness: the ASGI app wired to the non-owner runtime role."""

import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from pydantic import SecretStr

from qumind.api.app import create_app
from qumind.api.deps import SimilarityApiOperations
from qumind.api.ratelimit import RateLimiter
from qumind.core.auth.keys import generate_key
from qumind.core.auth.service import AuthService
from qumind.core.config import (
    FetchSettings,
    ModelRetrySettings,
    RetrievalSettings,
    SimilaritySettings,
    TopicSettings,
)
from qumind.core.db.session import Database
from qumind.core.documents.deletion import DocumentDeletion
from qumind.core.documents.service import DocumentService
from qumind.core.ingestion.commands import DocumentCommands
from qumind.core.ingestion.reads import CollectionReads
from qumind.core.ingestion.tasks import TaskEnqueuer
from qumind.core.jobs.commands import JobCommands
from qumind.core.jobs.context import PipelineContextFactory
from qumind.core.jobs.operations import JobOperations
from qumind.core.jobs.pipeline import PipelineRegistration
from qumind.core.jobs.queue import InMemoryTaskQueue
from qumind.core.jobs.registry import PipelineRegistry
from qumind.core.jobs.retrievals import RetrievalOperations
from qumind.core.jobs.service import JobService
from qumind.core.jobs.similarity import SimilarityOperations
from qumind.core.llm.gateway import ModelGateway
from qumind.core.metering.service import MeteringService
from qumind.core.net import AddressPolicy
from qumind.core.retrieval.targeted import TargetedRetriever
from qumind.core.similarity.service import SimilarityService, TextEmbedder
from qumind.core.tenancy.commands import NamespaceCommands
from qumind.core.topics.service import TopicService
from tests.fakes.echo_pipeline import ECHO_PIPELINE
from tests.fakes.file_store import FakeFileStore
from tests.integration.seeding import owner_engine, seed_api_key, seed_client_app
from tests.support.postgres import DbUrls
from tests.unit.api.conftest import FakeSimilarity, make_settings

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
            max_document_bytes=MAX_DOCUMENT_BYTES,
            max_file_bytes=MAX_FILE_BYTES,
            file_store=file_store,
            fetch_policy=AddressPolicy.from_settings(FetchSettings()),
        ),
        queue,
        deletion=DocumentDeletion(file_store=file_store, topics=TopicService(TopicSettings())),
    )


def _contexts(
    app_db: Database, embedding_model: str, metering: MeteringService
) -> PipelineContextFactory:
    return PipelineContextFactory(
        db=app_db,
        gateway=ModelGateway(models={}, retry=ModelRetrySettings(), client=httpx.AsyncClient()),
        recorders=metering,
        targeted=TargetedRetriever(TopicService(TopicSettings())),
        embedding_model=embedding_model,
    )


def retrieval_wiring(app_db: Database, embedding_model: str = "m") -> RetrievalOperations:
    """The real retrieval use case over the test database (no model server)."""
    contexts = _contexts(app_db, embedding_model, MeteringService(app_db, {}, "USD"))
    return RetrievalOperations(app_db, contexts, RetrievalSettings())


def job_wiring(
    app_db: Database,
    queue: TaskEnqueuer,
    registrations: Sequence[PipelineRegistration[Any, Any]] = (ECHO_PIPELINE,),
    embedding_model: str = "m",
) -> tuple[JobOperations, PipelineRegistry]:
    """Real job use cases over the test database; only ``registrations`` (echo) are known."""
    registry = PipelineRegistry()
    for registration in registrations:
        registry.register(registration)
    metering = MeteringService(app_db, {}, "USD")
    contexts = _contexts(app_db, embedding_model, metering)
    service = JobService(app_db, registry, context_factory=contexts.for_prevalidate)
    return JobOperations(app_db, JobCommands(service, queue), metering), registry


def similarity_wiring(
    app_db: Database,
    embedder: TextEmbedder | None = None,
    *,
    settings: SimilaritySettings | None = None,
    metering: MeteringService | None = None,
) -> SimilarityApiOperations:
    """Real ``SimilarityOperations`` over the test database (or a stub when no embedder)."""
    if embedder is None:
        return SimilarityOperations(
            app_db,
            _UnconfiguredSimilarity(),
            metering or MeteringService(app_db, {}, "USD"),
        )
    return SimilarityOperations(
        app_db,
        SimilarityService(embedder, settings),
        metering or MeteringService(app_db, {}, "USD"),
    )


class _UnconfiguredSimilarity:
    """Placeholder scorer for tests that never call similarity past namespace resolution."""

    async def score_pairs(self, request: Any, *, recorder: Any) -> Any:
        return await FakeSimilarity().score_pairs(uuid.UUID(int=0), "", request, request_id=None)


def build_app(
    app_db: Database,
    commands: DocumentCommands,
    queue: TaskEnqueuer,
    registrations: Sequence[PipelineRegistration[Any, Any]] = (ECHO_PIPELINE,),
    embedding_model: str = "m",
    *,
    similarity: SimilarityApiOperations | None = None,
    rate_limiter: RateLimiter | None = None,
) -> FastAPI:
    jobs, registry = job_wiring(app_db, queue, registrations, embedding_model)
    return create_app(
        make_settings(),
        auth=AuthService(app_db.control_plane_session, PEPPER),
        readiness=[],
        namespaces=NamespaceCommands(app_db, queue=queue),
        documents=commands,
        reads=CollectionReads(app_db),
        jobs=jobs,
        retrievals=retrieval_wiring(app_db, embedding_model),
        similarity=similarity or similarity_wiring(app_db),
        pipelines=registry,
        rate_limiter=rate_limiter,
    )


@pytest.fixture
async def api(
    app_db: Database, commands: DocumentCommands, queue: InMemoryTaskQueue
) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=build_app(app_db, commands, queue))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest.fixture
async def api_no_raise(
    app_db: Database, commands: DocumentCommands, queue: InMemoryTaskQueue
) -> AsyncIterator[httpx.AsyncClient]:
    """Like ``api`` but unhandled server errors come back as 500 responses."""
    transport = httpx.ASGITransport(
        app=build_app(app_db, commands, queue), raise_app_exceptions=False
    )
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
