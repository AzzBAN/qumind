"""Shared fixtures: settings, a fake key resolver, and an in-process ASGI client."""

import datetime as dt
import uuid
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from qumind.api.app import create_app
from qumind.api.deps import ReadinessCheck, RetrievalApiOperations, SimilarityApiOperations
from qumind.core.auth.errors import InvalidApiKey
from qumind.core.auth.schemas import ClientApp
from qumind.core.config import Env, Settings
from qumind.core.documents.errors import CollectionNotFound
from qumind.core.documents.models import DocumentStatus
from qumind.core.documents.schemas import (
    CollectionRead,
    CollectionUpsert,
    DocumentOutcome,
    DocumentUpsert,
    DocumentUpsertResult,
    IndexFollowUp,
)
from qumind.core.documents.status_repo import FailedDocument
from qumind.core.errors import QumindError
from qumind.core.ingestion.reads import CollectionStatusRead
from qumind.core.jobs.errors import IdempotencyKeyConflict, JobNotFound, UnknownPipeline
from qumind.core.jobs.models import JobStatus
from qumind.core.jobs.operations import JobDetail
from qumind.core.jobs.registry import PipelineRegistry
from qumind.core.jobs.retrievals import RetrievalQuery, RetrievalResult
from qumind.core.jobs.schemas import JobRead, SubmitResult
from qumind.core.metering.schemas import AttemptUsageSummary, JobUsageSummary, RoleUsageSummary
from qumind.core.similarity.schemas import SimilarityRequest, SimilarityResult
from qumind.core.tenancy.errors import NamespaceFrozen, NamespaceNotFound
from qumind.core.tenancy.models import NamespaceStatus
from qumind.core.tenancy.schemas import NamespaceRead
from qumind.core.topics.listing import DEFAULT_PAGE_SIZE, InvalidCursor, TopicPage, TopicSummary
from qumind.core.usage_types import AttemptOutcome
from tests.fakes.echo_pipeline import ECHO_PIPELINE

VALID_KEY = "qmk_valid"
CLIENT_APP_ID = uuid.UUID("11111111-1111-1111-1111-111111111111")


class FakeAuth:
    async def resolve_api_key(self, raw_key: str) -> ClientApp:
        if raw_key != VALID_KEY:
            raise InvalidApiKey
        return ClientApp(
            id=CLIENT_APP_ID, name="fake", created_at=dt.datetime(2026, 1, 1, tzinfo=dt.UTC)
        )


class FakeNamespaces:
    """In-memory stand-in for the namespace use cases (one client app)."""

    def __init__(self) -> None:
        self.rows: dict[str, NamespaceRead] = {}
        self.calls: list[tuple[str, uuid.UUID, str]] = []

    def _row(self, key: str, status: NamespaceStatus = NamespaceStatus.ACTIVE) -> NamespaceRead:
        return NamespaceRead(
            id=uuid.uuid4(),
            client_app_id=CLIENT_APP_ID,
            external_key=key,
            status=status,
            created_at=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
        )

    async def put(self, client_app_id: uuid.UUID, external_key: str) -> NamespaceRead:
        self.calls.append(("put", client_app_id, external_key))
        return self.rows.setdefault(external_key, self._row(external_key))

    async def freeze(self, client_app_id: uuid.UUID, external_key: str) -> NamespaceRead:
        self.calls.append(("freeze", client_app_id, external_key))
        if external_key not in self.rows:
            raise NamespaceNotFound
        row = self.rows[external_key].model_copy(
            update={
                "status": NamespaceStatus.FROZEN,
                "frozen_at": dt.datetime(2026, 1, 2, tzinfo=dt.UTC),
            }
        )
        self.rows[external_key] = row
        return row

    async def unfreeze(self, client_app_id: uuid.UUID, external_key: str) -> NamespaceRead:
        self.calls.append(("unfreeze", client_app_id, external_key))
        if external_key not in self.rows:
            raise NamespaceNotFound
        row = self.rows[external_key].model_copy(
            update={"status": NamespaceStatus.ACTIVE, "frozen_at": None}
        )
        self.rows[external_key] = row
        return row

    async def purge(self, client_app_id: uuid.UUID, external_key: str) -> None:
        self.calls.append(("purge", client_app_id, external_key))
        if external_key not in self.rows:
            raise NamespaceNotFound
        del self.rows[external_key]  # a purging namespace looks missing to the client


class FakeDocuments:
    """Records calls; returns canned results (one client app)."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[object, ...]]] = []
        self.attach_error: Exception | None = None
        self.fetch_error: Exception | None = None

    async def put_collection(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        collection_key: str,
        data: CollectionUpsert,
    ) -> CollectionRead:
        self.calls.append(("put_collection", (namespace_key, collection_key, data)))
        now = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)
        return CollectionRead(
            id=uuid.uuid4(),
            external_key=collection_key,
            title=data.title,
            metadata={},
            created_at=now,
            updated_at=now,
        )

    async def delete_collection(
        self, client_app_id: uuid.UUID, namespace_key: str, collection_key: str
    ) -> None:
        self.calls.append(("delete_collection", (namespace_key, collection_key)))

    async def put_document(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        collection_key: str,
        document_key: str,
        data: DocumentUpsert,
    ) -> DocumentUpsertResult:
        self.calls.append(("put_document", (namespace_key, collection_key, document_key, data)))
        return DocumentUpsertResult(
            document_id=uuid.uuid4(),
            collection_id=uuid.uuid4(),
            document_key=document_key,
            status=DocumentStatus.PENDING,
            outcome=DocumentOutcome.CREATED,
            follow_up=IndexFollowUp("h"),
            content_hash="h",
        )

    async def attach_file(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        collection_key: str,
        document_key: str,
        *,
        data: bytes,
        content_type: str,
    ) -> DocumentUpsertResult:
        self.calls.append(
            ("attach_file", (namespace_key, collection_key, document_key, data, content_type))
        )
        if self.attach_error is not None:
            raise self.attach_error
        return DocumentUpsertResult(
            document_id=uuid.uuid4(),
            collection_id=uuid.uuid4(),
            document_key=document_key,
            status=DocumentStatus.PENDING,
            outcome=DocumentOutcome.CONTENT_CHANGED,
            follow_up=IndexFollowUp("h"),
            content_hash="h",
        )

    async def request_fetch(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        collection_key: str,
        document_key: str,
        url: str,
    ) -> DocumentUpsertResult:
        self.calls.append(("request_fetch", (namespace_key, collection_key, document_key, url)))
        if self.fetch_error is not None:
            raise self.fetch_error
        return DocumentUpsertResult(
            document_id=uuid.uuid4(),
            collection_id=uuid.uuid4(),
            document_key=document_key,
            status=DocumentStatus.PENDING,
            outcome=DocumentOutcome.FETCH_QUEUED,
            follow_up=None,
            content_hash=None,
        )

    async def delete_document(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        collection_key: str,
        document_key: str,
    ) -> None:
        self.calls.append(("delete_document", (namespace_key, collection_key, document_key)))


class FakeCheck:
    def __init__(self, name: str, *, fail: bool = False) -> None:
        self.name = name
        self._fail = fail

    async def check(self) -> None:
        if self._fail:
            msg = "connection refused to postgres://secret-host"
            raise ConnectionError(msg)


def make_settings(env: Env = Env.TEST, max_body: int = 1024) -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]  # pydantic-settings init kwarg
        env=env,
        database_url=SecretStr("postgresql+asyncpg://app:x@localhost/q"),
        redis_url=SecretStr("redis://localhost:6379/0"),
        api_key_pepper=SecretStr("p"),
        secret_encryption_key=SecretStr("k"),
        max_request_body_bytes=max_body,
    )


class FakeReads:
    """Scripted collection reads: ``topics`` are served in pages by cursor."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[object, ...]]] = []
        self.topics: list[TopicSummary] = []
        self.missing: bool = False
        self.status: CollectionStatusRead = CollectionStatusRead(
            document_count=6,
            pending_count=2,
            indexed_count=3,
            failed_count=1,
            chunk_count=40,
            topic_count=5,
            embedding_model="embed-v1",
            last_indexed_at=dt.datetime(2026, 11, 17, 8, 30, tzinfo=dt.UTC),
            failed_documents=(FailedDocument("bad-doc", "empty_file", "The file has no text"),),
        )

    async def collection_status(
        self, client_app_id: uuid.UUID, namespace_key: str, collection_key: str
    ) -> CollectionStatusRead:
        self.calls.append(("collection_status", (namespace_key, collection_key)))
        if self.missing:
            raise CollectionNotFound
        return self.status

    async def list_topics(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        collection_key: str,
        *,
        cursor: str | None = None,
        limit: int = DEFAULT_PAGE_SIZE,
    ) -> TopicPage:
        self.calls.append(("list_topics", (namespace_key, collection_key, cursor, limit)))
        if self.missing:
            raise CollectionNotFound
        if cursor == "bad":
            raise InvalidCursor
        start = int(cursor) if cursor else 0
        items = tuple(self.topics[start : start + limit])
        more = start + limit < len(self.topics)
        return TopicPage(items=items, next_cursor=str(start + limit) if more else None)


T0 = dt.datetime(2026, 11, 17, 9, 0, tzinfo=dt.UTC)


class FakeJobs:
    """In-memory job operations: one job per ``(namespace, idempotency_key)``."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[object, ...]]] = []
        self.jobs: dict[tuple[str, str], tuple[JobRead, str]] = {}
        self.frozen: set[str] = set()
        self.stored_errors: dict[uuid.UUID, dict[str, Any]] = {}
        self.unknown_pipelines: set[str] = set()
        self.submit_error: QumindError | None = None
        self.missing_namespaces: set[str] = set()
        self.known: dict[uuid.UUID, tuple[str, JobRead]] = {}

    def _job(self, pipeline: str, key: str, job_input: Mapping[str, Any]) -> JobRead:
        return JobRead(
            id=uuid.uuid4(),
            namespace_id=uuid.uuid4(),
            pipeline=pipeline,
            idempotency_key=key,
            status=JobStatus.QUEUED,
            input=dict(job_input),
            attempts=0,
            created_at=T0,
            updated_at=T0,
        )

    async def submit(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        *,
        pipeline: str,
        idempotency_key: str,
        job_input: Mapping[str, Any],
    ) -> SubmitResult:
        self.calls.append(("submit", (namespace_key, pipeline, idempotency_key, dict(job_input))))
        if namespace_key in self.missing_namespaces:
            raise NamespaceNotFound
        if namespace_key in self.frozen:
            raise NamespaceFrozen
        if pipeline in self.unknown_pipelines:
            raise UnknownPipeline
        if self.submit_error is not None:
            raise self.submit_error
        existing = self.jobs.get((namespace_key, idempotency_key))
        if existing is not None:
            job, body = existing
            if body != repr((pipeline, sorted(job_input.items()))):
                raise IdempotencyKeyConflict
            return SubmitResult(job, is_duplicate=True)
        job = self._job(pipeline, idempotency_key, job_input)
        self.jobs[(namespace_key, idempotency_key)] = (
            job,
            repr((pipeline, sorted(job_input.items()))),
        )
        self.known[job.id] = (namespace_key, job)
        return SubmitResult(job, is_duplicate=False)

    async def get(
        self, client_app_id: uuid.UUID, namespace_key: str, job_id: uuid.UUID
    ) -> JobDetail:
        self.calls.append(("get", (namespace_key, job_id)))
        if namespace_key in self.missing_namespaces:
            raise NamespaceNotFound
        found = self.known.get(job_id)
        if found is None or found[0] != namespace_key:
            raise JobNotFound
        usage = JobUsageSummary(
            job_id=job_id,
            by_role=(
                RoleUsageSummary(
                    role="generator",
                    currency="USD",
                    attempts=2,
                    input_tokens=100,
                    output_tokens=40,
                    estimated_input_tokens=7,
                    duration_ms=900,
                    cost_micros=1234,
                    outcome_counts={AttemptOutcome.SUCCEEDED: 1, AttemptOutcome.TIMEOUT: 1},
                ),
            ),
            by_attempt=(
                AttemptUsageSummary(1, 1, 0, 0, 7, 400, {"USD": 0}),
                AttemptUsageSummary(2, 1, 100, 40, 0, 500, {"USD": 1234}),
            ),
        )
        job = found[1]
        if job.id in self.stored_errors:
            job = job.model_copy(
                update={"status": JobStatus.FAILED, "error": self.stored_errors[job.id]}
            )
        return JobDetail(job=job, usage=usage)


class FakeRetrievals:
    """Records queries; returns an empty result unless ``error`` is set."""

    def __init__(self) -> None:
        self.calls: list[RetrievalQuery] = []
        self.error: Exception | None = None

    async def retrieve(
        self, client_app_id: uuid.UUID, namespace_key: str, query: RetrievalQuery
    ) -> RetrievalResult:
        self.calls.append(query)
        if self.error is not None:
            raise self.error
        return RetrievalResult("full_scope", "m", (), (), (), 0, 100)


class FakeSimilarity:
    """Records requests; returns an empty pair list unless ``error`` is set."""

    def __init__(self) -> None:
        self.calls: list[tuple[uuid.UUID, str, SimilarityRequest, uuid.UUID | None]] = []
        self.error: Exception | None = None

    async def score_pairs(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        request: SimilarityRequest,
        *,
        request_id: uuid.UUID | None = None,
    ) -> SimilarityResult:
        self.calls.append((client_app_id, namespace_key, request, request_id))
        if self.error is not None:
            raise self.error
        return SimilarityResult(embedding_model="embedder-v1", pairs=())


type ClientFactory = Callable[..., httpx.AsyncClient]


@pytest.fixture
async def make_client() -> AsyncIterator[ClientFactory]:
    clients: list[httpx.AsyncClient] = []

    def factory(
        *,
        env: Env = Env.TEST,
        max_body: int = 1024,
        checks: Sequence[ReadinessCheck] = (),
        raise_app_exceptions: bool = False,
        registry: PipelineRegistry | None = None,
        retrievals: RetrievalApiOperations | None = None,
        similarity: SimilarityApiOperations | None = None,
    ) -> httpx.AsyncClient:
        if registry is None:
            registry = PipelineRegistry()
            registry.register(ECHO_PIPELINE)
        app = create_app(
            make_settings(env, max_body),
            auth=FakeAuth(),
            readiness=checks,
            namespaces=FakeNamespaces(),
            documents=FakeDocuments(),
            reads=FakeReads(),
            jobs=FakeJobs(),
            retrievals=retrievals or FakeRetrievals(),
            similarity=similarity or FakeSimilarity(),
            pipelines=registry,
        )
        factory.app = app  # type: ignore[attr-defined]  # test convenience
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=raise_app_exceptions)
        client = httpx.AsyncClient(transport=transport, base_url="http://test")
        clients.append(client)
        return client

    yield factory
    for client in clients:
        await client.aclose()
