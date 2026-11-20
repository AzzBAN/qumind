"""FastAPI dependencies and the Protocols the API layer depends on."""

import uuid
from collections.abc import Mapping
from typing import Annotated, Any, Protocol

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from structlog.contextvars import bind_contextvars

from qumind.core.auth.errors import InvalidApiKey
from qumind.core.auth.schemas import ClientApp
from qumind.core.documents.schemas import (
    CollectionRead,
    CollectionUpsert,
    DocumentUpsert,
    DocumentUpsertResult,
)
from qumind.core.ingestion.reads import CollectionStatusRead
from qumind.core.jobs.operations import JobDetail
from qumind.core.jobs.retrievals import RetrievalQuery, RetrievalResult
from qumind.core.jobs.schemas import SubmitResult
from qumind.core.similarity.schemas import SimilarityRequest, SimilarityResult
from qumind.core.tenancy.schemas import NamespaceRead
from qumind.core.topics.listing import DEFAULT_PAGE_SIZE, TopicPage

_bearer = HTTPBearer(auto_error=False, description="Client app API key")


class ApiKeyResolver(Protocol):
    """Satisfied by ``core.auth.service.AuthService``."""

    async def resolve_api_key(self, raw_key: str) -> ClientApp: ...


class ReadinessCheck(Protocol):
    """A dependency probe for ``/readyz``. ``check`` raises when the dependency is down."""

    name: str

    async def check(self) -> None: ...


class NamespaceOperations(Protocol):
    """Satisfied by ``core.tenancy.commands.NamespaceCommands``."""

    async def put(self, client_app_id: uuid.UUID, external_key: str) -> NamespaceRead: ...

    async def freeze(self, client_app_id: uuid.UUID, external_key: str) -> NamespaceRead: ...

    async def unfreeze(self, client_app_id: uuid.UUID, external_key: str) -> NamespaceRead: ...

    async def purge(self, client_app_id: uuid.UUID, external_key: str) -> None: ...


class DocumentOperations(Protocol):
    """Satisfied by ``core.ingestion.commands.DocumentCommands``."""

    async def put_collection(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        collection_key: str,
        data: CollectionUpsert,
    ) -> CollectionRead: ...

    async def delete_collection(
        self, client_app_id: uuid.UUID, namespace_key: str, collection_key: str
    ) -> None: ...

    async def put_document(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        collection_key: str,
        document_key: str,
        data: DocumentUpsert,
    ) -> DocumentUpsertResult: ...

    async def attach_file(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        collection_key: str,
        document_key: str,
        *,
        data: bytes,
        content_type: str,
    ) -> DocumentUpsertResult: ...

    async def request_fetch(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        collection_key: str,
        document_key: str,
        url: str,
    ) -> DocumentUpsertResult: ...

    async def delete_document(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        collection_key: str,
        document_key: str,
    ) -> None: ...


class CollectionReadOperations(Protocol):
    """Satisfied by ``core.ingestion.reads.CollectionReads``."""

    async def collection_status(
        self, client_app_id: uuid.UUID, namespace_key: str, collection_key: str
    ) -> CollectionStatusRead: ...

    async def list_topics(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        collection_key: str,
        *,
        cursor: str | None = None,
        limit: int = DEFAULT_PAGE_SIZE,
    ) -> TopicPage: ...


class JobApiOperations(Protocol):
    """Satisfied by ``core.jobs.operations.JobOperations``."""

    async def submit(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        *,
        pipeline: str,
        idempotency_key: str,
        job_input: Mapping[str, Any],
    ) -> SubmitResult: ...

    async def get(
        self, client_app_id: uuid.UUID, namespace_key: str, job_id: uuid.UUID
    ) -> JobDetail: ...


class RetrievalApiOperations(Protocol):
    """Satisfied by ``core.jobs.retrievals.RetrievalOperations``."""

    async def retrieve(
        self, client_app_id: uuid.UUID, namespace_key: str, query: RetrievalQuery
    ) -> RetrievalResult: ...


class SimilarityApiOperations(Protocol):
    """Satisfied by ``core.jobs.similarity.SimilarityOperations``."""

    async def score_pairs(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        request: SimilarityRequest,
        *,
        request_id: uuid.UUID | None = None,
    ) -> SimilarityResult: ...


def get_similarity(request: Request) -> SimilarityApiOperations:
    operations: SimilarityApiOperations = request.app.state.similarity
    return operations


def get_retrievals(request: Request) -> RetrievalApiOperations:
    operations: RetrievalApiOperations = request.app.state.retrievals
    return operations


def get_jobs(request: Request) -> JobApiOperations:
    operations: JobApiOperations = request.app.state.jobs
    return operations


def get_reads(request: Request) -> CollectionReadOperations:
    operations: CollectionReadOperations = request.app.state.reads
    return operations


def get_documents(request: Request) -> DocumentOperations:
    operations: DocumentOperations = request.app.state.documents
    return operations


def get_namespaces(request: Request) -> NamespaceOperations:
    operations: NamespaceOperations = request.app.state.namespaces
    return operations


def get_auth(request: Request) -> ApiKeyResolver:
    resolver: ApiKeyResolver = request.app.state.auth
    return resolver


async def require_client_app(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    auth: Annotated[ApiKeyResolver, Depends(get_auth)],
) -> ClientApp:
    """Resolve the Bearer API key to its client app; any miss is the same 401."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise InvalidApiKey
    client_app = await auth.resolve_api_key(credentials.credentials)
    bind_contextvars(client_app_id=str(client_app.id))
    return client_app
