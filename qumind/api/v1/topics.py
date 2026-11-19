"""``/v1/namespaces/{namespace}/collections/{collection}``: topic listing and indexing status."""

import uuid
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, ConfigDict, Field

from qumind.api.deps import CollectionReadOperations, get_reads, require_client_app
from qumind.api.v1.keys import ExternalKey
from qumind.api.v1.responses import (
    AUTH_NOTE,
    BAD_REQUEST,
    INTERNAL,
    ISOLATION_NOTE,
    TOO_LARGE,
    UNAUTHORIZED,
    error,
    invalid,
)
from qumind.core.auth.schemas import ClientApp
from qumind.core.ingestion.reads import MAX_FAILED_DOCUMENTS, CollectionStatusRead
from qumind.core.topics.listing import DEFAULT_PAGE_SIZE, MAX_PAGE_SIZE, TopicPage

router = APIRouter(
    prefix="/namespaces/{namespace}/collections/{collection}", tags=["collections", "topics"]
)

MAX_CURSOR_LENGTH = 512

_NOT_FOUND = error(
    "`namespace_not_found` (no such namespace for this client app, including other client apps' "
    "namespaces and namespaces being deleted) or `collection_not_found`"
)
_PURGING = error("`namespace_purging`: the namespace is being deleted; retry later")
_INVALID_LIST = invalid(
    "`validation_error` (`limit` outside 1 to 100, or a key is malformed) or `invalid_cursor` "
    "(the cursor was not issued by this API)"
)
_INVALID = invalid("`validation_error`: a key in the path is malformed")


class TopicResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: uuid.UUID = Field(
        description="Canonical topic ID; the ID to send when targeting topics",
        examples=["5b1c0a0e-6d0f-4a9b-9a53-0c7d6a2f3e11"],
    )
    label: str = Field(description="Short name of the topic", examples=["Photosynthesis"])
    description: str = Field(
        description="What the topic covers",
        examples=["How plants turn light into chemical energy."],
    )
    document_count: int = Field(
        description="Number of documents in the collection that currently cover the topic (>= 1)",
        examples=[3],
    )


class TopicListResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    items: list[TopicResponse] = Field(description="Topics on this page, oldest first")
    next_cursor: str | None = Field(
        description="Pass as `cursor` to get the next page; null on the last page",
        examples=["MjAyNi0xMS0xN1QwMDowMDowMCswMDowMHw1YjFj"],
    )


class FailedDocumentResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    document_key: str = Field(
        description="The client-supplied key of the document", examples=["guide-3"]
    )
    code: str = Field(
        description="Stable, extensible code of the document's `index_error`",
        examples=["empty_file"],
    )
    message: str = Field(
        description="Client-safe sentence saying why indexing failed",
        examples=["The file has no text"],
    )


class CollectionStatusResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    collection: str = Field(description="The client-supplied collection key", examples=["handbook"])
    document_count: int = Field(description="Documents in the collection", examples=[12])
    pending_count: int = Field(
        description="Documents waiting to be indexed, or being indexed", examples=[2]
    )
    indexed_count: int = Field(description="Documents indexed and served", examples=[9])
    failed_count: int = Field(
        description="Documents whose last indexing attempt failed (see the document's "
        "`index_error`); `failed_documents` lists up to the first "
        f"{MAX_FAILED_DOCUMENTS} of them",
        examples=[1],
    )
    chunk_count: int = Field(
        description="Searchable chunks: those of each document's currently served version",
        examples=[240],
    )
    topic_count: int = Field(
        description="Canonical topics that at least one document currently covers; the number "
        "`GET .../topics` lists",
        examples=[18],
    )
    embedding_model: str | None = Field(
        description="Embedding model of the newest searchable chunk; null when nothing is "
        "searchable yet",
        examples=["embedder-v1"],
    )
    last_indexed_at: datetime | None = Field(
        description="When the newest searchable chunk was written (ISO 8601 UTC); null when "
        "nothing is searchable yet",
        examples=["2026-11-17T08:30:00Z"],
    )
    is_ready: bool = Field(
        description="True when at least one document is indexed and no document is pending or "
        "failed, so the collection is fully searchable and nothing is still changing. False "
        "means `pending_count` or `failed_count` is above zero, or nothing is indexed yet",
        examples=[True],
    )
    failed_documents: list[FailedDocumentResponse] = Field(
        description=f"Failed documents ordered by key, capped at {MAX_FAILED_DOCUMENTS}; compare "
        "its length with `failed_count` to see whether it is truncated",
    )


def _to_list_response(page: TopicPage) -> TopicListResponse:
    return TopicListResponse(
        items=[
            TopicResponse(
                id=t.id, label=t.label, description=t.description, document_count=t.document_count
            )
            for t in page.items
        ],
        next_cursor=page.next_cursor,
    )


def _to_status_response(collection: str, status: CollectionStatusRead) -> CollectionStatusResponse:
    return CollectionStatusResponse(
        collection=collection,
        document_count=status.document_count,
        pending_count=status.pending_count,
        indexed_count=status.indexed_count,
        failed_count=status.failed_count,
        chunk_count=status.chunk_count,
        topic_count=status.topic_count,
        embedding_model=status.embedding_model,
        last_indexed_at=status.last_indexed_at,
        is_ready=status.is_ready,
        failed_documents=[
            FailedDocumentResponse(document_key=f.document_key, code=f.code, message=f.message)
            for f in status.failed_documents
        ],
    )


@router.get(
    "/topics",
    summary="List a collection's topics",
    description=(
        "Lists the canonical topics extracted from the collection's documents, oldest first, "
        "with cursor pagination. Topics that no document covers any more are not listed. "
        "A topic that was merged into another keeps working as a topic ID in requests but is "
        "never listed.\n\n"
        "**Pagination.** Send `limit` (1 to 100, default 50). Pass the previous page's "
        "`next_cursor` as `cursor` for the next page; `next_cursor` is null on the last page. "
        "Cursors are opaque.\n\n"
        f"**Auth.** {AUTH_NOTE}\n\n"
        f"**Namespace rules.** {ISOLATION_NOTE} Frozen namespaces can be read.\n\n"
        "**Side effects.** None.\n\n"
        "**Errors.** `404 namespace_not_found` or `collection_not_found`, "
        "`422 validation_error` or `invalid_cursor`."
    ),
    response_model=TopicListResponse,
    responses={
        400: BAD_REQUEST,
        401: UNAUTHORIZED,
        404: _NOT_FOUND,
        409: _PURGING,
        413: TOO_LARGE,
        422: _INVALID_LIST,
        500: INTERNAL,
    },
)
async def list_topics(
    namespace: ExternalKey,
    collection: ExternalKey,
    client_app: Annotated[ClientApp, Depends(require_client_app)],
    reads: Annotated[CollectionReadOperations, Depends(get_reads)],
    cursor: Annotated[
        str | None,
        Query(
            max_length=MAX_CURSOR_LENGTH,
            description="`next_cursor` of the previous page; omit for the first page",
        ),
    ] = None,
    limit: Annotated[
        int,
        Query(
            ge=1,
            le=MAX_PAGE_SIZE,
            description=f"Page size, 1 to {MAX_PAGE_SIZE}",
            examples=[DEFAULT_PAGE_SIZE],
        ),
    ] = DEFAULT_PAGE_SIZE,
) -> TopicListResponse:
    page = await reads.list_topics(client_app.id, namespace, collection, cursor=cursor, limit=limit)
    return _to_list_response(page)


@router.get(
    "/status",
    summary="Get a collection's indexing status",
    description=(
        "Reports whether the collection is ready for a job and, if not, why. It counts the "
        "documents by indexing status, shows what is searchable now (`chunk_count`, "
        "`topic_count`, `embedding_model`, `last_indexed_at`), and lists up to "
        f"{MAX_FAILED_DOCUMENTS} failed documents with their error code and a client-safe "
        "message. `is_ready` is true when at least one document is indexed and none is pending "
        "or failed. A document is `pending` until its first index "
        "run succeeds or fails, `indexed` while it is served, and `failed` when its latest "
        "attempt failed (its `index_error` says why; the previous version, if any, is still "
        "served).\n\n"
        f"**Auth.** {AUTH_NOTE}\n\n"
        f"**Namespace rules.** {ISOLATION_NOTE} Frozen namespaces can be read.\n\n"
        "**Side effects.** None.\n\n"
        "**Errors.** `404 namespace_not_found` or `collection_not_found`."
    ),
    response_model=CollectionStatusResponse,
    responses={
        400: BAD_REQUEST,
        401: UNAUTHORIZED,
        404: _NOT_FOUND,
        409: _PURGING,
        413: TOO_LARGE,
        422: _INVALID,
        500: INTERNAL,
    },
)
async def get_collection_status(
    namespace: ExternalKey,
    collection: ExternalKey,
    client_app: Annotated[ClientApp, Depends(require_client_app)],
    reads: Annotated[CollectionReadOperations, Depends(get_reads)],
) -> CollectionStatusResponse:
    status = await reads.collection_status(client_app.id, namespace, collection)
    return _to_status_response(collection, status)
