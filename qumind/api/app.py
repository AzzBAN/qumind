"""FastAPI application factory. Wiring only: no business logic."""

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from redis.asyncio import Redis
from starlette.types import Lifespan

from qumind.api import health
from qumind.api.deps import (
    ApiKeyResolver,
    CollectionReadOperations,
    DocumentOperations,
    NamespaceOperations,
    ReadinessCheck,
)
from qumind.api.errors import register_exception_handlers
from qumind.api.middleware import BodySizeLimitMiddleware, RequestIdMiddleware
from qumind.api.v1 import collections as collection_routes
from qumind.api.v1 import documents as document_routes
from qumind.api.v1 import files as file_routes
from qumind.api.v1 import namespaces as namespace_routes
from qumind.api.v1 import topics as topic_routes
from qumind.core.auth.service import AuthService
from qumind.core.config import Settings
from qumind.core.db.engine import create_app_engine
from qumind.core.db.session import Database
from qumind.core.documents.service import DocumentService
from qumind.core.documents.storage import LocalDiskFileStore
from qumind.core.ingestion.commands import DocumentCommands
from qumind.core.ingestion.reads import CollectionReads
from qumind.core.jobs.queue import InMemoryTaskQueue
from qumind.core.llm.startup import warn_unauthenticated_model_roles
from qumind.core.net import AddressPolicy
from qumind.core.tenancy.commands import NamespaceCommands
from qumind.core.topics.service import TopicService

MODEL_PROBE_TIMEOUT_S = 2.0


def create_app(
    settings: Settings,
    *,
    auth: ApiKeyResolver,
    readiness: Sequence[ReadinessCheck],
    namespaces: NamespaceOperations,
    documents: DocumentOperations,
    reads: CollectionReadOperations,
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
    register_exception_handlers(app, settings)
    app.include_router(health.router)
    app.include_router(namespace_routes.router, prefix="/v1")
    app.include_router(collection_routes.router, prefix="/v1")
    app.include_router(document_routes.router, prefix="/v1")
    app.include_router(file_routes.router, prefix="/v1")
    app.include_router(topic_routes.router, prefix="/v1")
    # Added last = outermost: the request id exists before the size limit can reject.
    app.add_middleware(BodySizeLimitMiddleware, settings=settings)
    app.add_middleware(RequestIdMiddleware)
    return app


def build_app(settings: Settings | None = None) -> FastAPI:
    """Production wiring (``uvicorn --factory qumind.api.app:build_app``)."""
    resolved = settings or Settings()  # type: ignore[call-arg]  # values come from env
    database = Database(create_app_engine(resolved))
    redis = Redis.from_url(resolved.redis_url.get_secret_value())
    http = httpx.AsyncClient(timeout=MODEL_PROBE_TIMEOUT_S)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        warn_unauthenticated_model_roles(resolved)
        try:
            yield
        finally:
            await http.aclose()
            await redis.aclose()
            await database.dispose()

    return create_app(
        resolved,
        auth=AuthService(database.control_plane_session, resolved.api_key_pepper),
        namespaces=NamespaceCommands(database),
        documents=DocumentCommands(
            database,
            DocumentService(
                topics=TopicService(resolved.topics),
                max_document_bytes=resolved.max_document_bytes,
                max_file_bytes=resolved.max_file_bytes,
                file_store=LocalDiskFileStore(resolved.file_storage_root),
                fetch_policy=AddressPolicy.from_settings(resolved.fetch),
            ),
            # Placeholder until the Redis-backed queue lands (P1-41): tasks are NOT delivered.
            InMemoryTaskQueue(),
        ),
        reads=CollectionReads(database),
        readiness=[
            health.DatabaseCheck(database),
            health.RedisCheck(redis),
            *health.model_server_checks(resolved, http),
        ],
        lifespan=lifespan,
    )
