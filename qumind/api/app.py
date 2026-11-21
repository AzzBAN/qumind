"""FastAPI application factory. Wiring only: no business logic."""

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import Depends, FastAPI
from redis.asyncio import Redis
from starlette.types import Lifespan

from qumind.api import health
from qumind.api.deps import (
    ApiKeyResolver,
    CollectionReadOperations,
    DocumentOperations,
    JobApiOperations,
    NamespaceOperations,
    ReadinessCheck,
    RetrievalApiOperations,
    SimilarityApiOperations,
)
from qumind.api.errors import ErrorEnvelope, register_exception_handlers
from qumind.api.middleware import BodySizeLimitMiddleware, RequestIdMiddleware
from qumind.api.ratelimit import (
    RateLimiter,
    RedisWindowCounter,
    enforce_rate_limit,
)
from qumind.api.tracing import instrument_fastapi
from qumind.api.v1 import collections as collection_routes
from qumind.api.v1 import documents as document_routes
from qumind.api.v1 import files as file_routes
from qumind.api.v1 import jobs as job_routes
from qumind.api.v1 import namespaces as namespace_routes
from qumind.api.v1 import retrievals as retrieval_routes
from qumind.api.v1 import similarity as similarity_routes
from qumind.api.v1 import topics as topic_routes
from qumind.core.auth.service import AuthService
from qumind.core.config import Settings
from qumind.core.db.engine import create_app_engine
from qumind.core.db.session import Database
from qumind.core.documents.deletion import DocumentDeletion
from qumind.core.documents.service import DocumentService
from qumind.core.documents.storage import LocalDiskFileStore
from qumind.core.ingestion.commands import DocumentCommands
from qumind.core.ingestion.reads import CollectionReads
from qumind.core.jobs.arq_queue import ArqTaskQueue, create_arq_pool
from qumind.core.jobs.commands import JobCommands
from qumind.core.jobs.context import PipelineContextFactory
from qumind.core.jobs.operations import JobOperations
from qumind.core.jobs.registry import PipelineRegistry
from qumind.core.jobs.retrievals import RetrievalOperations
from qumind.core.jobs.service import JobService
from qumind.core.jobs.similarity import SimilarityOperations
from qumind.core.llm.embedder import Embedder
from qumind.core.llm.gateway import ModelGateway
from qumind.core.llm.startup import warn_unauthenticated_model_roles
from qumind.core.llm.transport import build_http_client
from qumind.core.metering.service import MeteringService
from qumind.core.net import AddressPolicy
from qumind.core.observability import (
    configure_telemetry,
    instrument_httpx,
    instrument_sqlalchemy,
)
from qumind.core.retrieval.targeted import TargetedRetriever
from qumind.core.similarity.service import SimilarityService
from qumind.core.tenancy.commands import NamespaceCommands
from qumind.core.topics.service import TopicService

MODEL_PROBE_TIMEOUT_S = 2.0

_V1_RESPONSES: dict[int | str, dict[str, Any]] = {
    429: {
        "model": ErrorEnvelope,
        "description": (
            "`rate_limited`: the client app exceeded its per-window request quota; wait the "
            "number of seconds in the `Retry-After` header"
        ),
        "headers": {
            "Retry-After": {
                "description": "Seconds until the current rate-limit window ends",
                "schema": {"type": "integer", "minimum": 1},
            }
        },
    }
}


def create_app(
    settings: Settings,
    *,
    auth: ApiKeyResolver,
    readiness: Sequence[ReadinessCheck],
    namespaces: NamespaceOperations,
    documents: DocumentOperations,
    reads: CollectionReadOperations,
    jobs: JobApiOperations,
    retrievals: RetrievalApiOperations,
    similarity: SimilarityApiOperations,
    pipelines: PipelineRegistry,
    rate_limiter: RateLimiter | None = None,
    lifespan: Lifespan[FastAPI] | None = None,
) -> FastAPI:
    """Build the app from already-constructed collaborators (tests pass fakes)."""
    app = FastAPI(title="Qumind", version="1.0.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.auth = auth
    app.state.readiness = list(readiness)
    app.state.namespaces = namespaces
    app.state.documents = documents
    app.state.reads = reads
    app.state.jobs = jobs
    app.state.retrievals = retrievals
    app.state.similarity = similarity
    app.state.rate_limiter = rate_limiter
    register_exception_handlers(app, settings)
    app.include_router(health.router)
    for router in (
        namespace_routes.router,
        collection_routes.router,
        document_routes.router,
        file_routes.router,
        topic_routes.router,
        retrieval_routes.router,
        similarity_routes.router,
        job_routes.build_router(pipelines),
    ):
        # Rate limit runs after API-key auth: enforce_rate_limit depends on require_client_app.
        app.include_router(
            router,
            prefix="/v1",
            dependencies=[Depends(enforce_rate_limit)],
            responses=_V1_RESPONSES,
        )
    # Added last = outermost: the request id exists before the size limit can reject.
    app.add_middleware(BodySizeLimitMiddleware, settings=settings)
    app.add_middleware(RequestIdMiddleware)
    return app


def build_app(settings: Settings | None = None) -> FastAPI:
    """Production wiring (``uvicorn --factory qumind.api.app:build_app``)."""
    resolved = settings or Settings()  # type: ignore[call-arg]  # values come from env
    # Spec D40: config-only check before allocating clients or engines (no live model probe).
    pipelines = PipelineRegistry.from_entry_points()
    pipelines.check_required_roles(resolved.models)
    database = Database(create_app_engine(resolved))
    tracing = configure_telemetry(
        endpoint=resolved.otlp_endpoint, service_name=resolved.otel_service_name
    )
    if tracing:
        instrument_httpx()
        instrument_sqlalchemy(database.engine)
    redis = Redis.from_url(
        resolved.redis_url.get_secret_value(),
        socket_connect_timeout=resolved.redis.connect_timeout_s,
        socket_timeout=resolved.redis.socket_timeout_s,
    )
    arq_pool = create_arq_pool(
        resolved.redis_url.get_secret_value(),
        connect_timeout_s=resolved.redis.connect_timeout_s,
        socket_timeout_s=resolved.redis.socket_timeout_s,
    )
    http = httpx.AsyncClient(timeout=MODEL_PROBE_TIMEOUT_S)
    file_store = LocalDiskFileStore(resolved.file_storage_root)
    queue = ArqTaskQueue(
        arq_pool, timeout_s=resolved.redis.enqueue_timeout_s
    )  # shared wire format with qumind-worker
    topics = TopicService(resolved.topics)
    # prevalidate runs cheap checks only, but its context still carries a gateway.
    model_http = build_http_client(resolved.models)
    metering = MeteringService(database, resolved.models, resolved.cost_currency)
    model_gateway = ModelGateway.from_settings(resolved, model_http)
    embedder = Embedder.from_settings(model_gateway, resolved)
    contexts = PipelineContextFactory(
        db=database,
        gateway=model_gateway,
        recorders=metering,
        targeted=TargetedRetriever(topics),
        embedding_model=embedder.model,
    )
    job_service = JobService(database, pipelines, context_factory=contexts.for_prevalidate)
    similarity_ops = SimilarityOperations(
        database, SimilarityService(embedder, resolved.similarity), metering
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        warn_unauthenticated_model_roles(resolved)
        try:
            yield
        finally:
            await http.aclose()
            await model_http.aclose()
            await redis.aclose()
            await arq_pool.aclose()
            await database.dispose()

    app = create_app(
        resolved,
        auth=AuthService(database.control_plane_session, resolved.api_key_pepper),
        namespaces=NamespaceCommands(database, queue=queue),
        documents=DocumentCommands(
            database,
            DocumentService(
                max_document_bytes=resolved.max_document_bytes,
                max_file_bytes=resolved.max_file_bytes,
                file_store=file_store,
                fetch_policy=AddressPolicy.from_settings(resolved.fetch),
            ),
            queue,
            deletion=DocumentDeletion(file_store=file_store, topics=topics),
        ),
        reads=CollectionReads(database),
        jobs=JobOperations(database, JobCommands(job_service, queue), metering),
        retrievals=RetrievalOperations(database, contexts, resolved.retrieval),
        similarity=similarity_ops,
        pipelines=pipelines,
        rate_limiter=RateLimiter(RedisWindowCounter(redis), resolved.rate_limit),
        readiness=[
            health.DatabaseCheck(database),
            health.RedisCheck(redis),
            *health.model_server_checks(resolved, http),
        ],
        lifespan=lifespan,
    )
    if tracing:
        instrument_fastapi(app)
    return app
