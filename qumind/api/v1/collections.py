"""``/v1/namespaces/{namespace}/collections``: upsert and delete a collection."""

from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Response, status
from pydantic import BaseModel, ConfigDict, Field

from qumind.api.deps import DocumentOperations, get_documents, require_client_app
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
from qumind.core.documents.schemas import CollectionRead, CollectionUpsert

router = APIRouter(prefix="/namespaces/{namespace}/collections", tags=["collections"])

_NOT_FOUND = error(
    "`namespace_not_found` (no such namespace for this client app, including other client apps' "
    "namespaces and namespaces being deleted) or `collection_not_found`"
)
_PURGING = error("`namespace_purging`: the namespace is being deleted; retry later")
_INVALID = invalid("`validation_error`: a key or body field is missing, malformed, or not allowed")


class CollectionResponse(BaseModel):
    """A collection as the client sees it. Internal ids are never exposed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    collection: str = Field(description="The client-supplied collection key", examples=["handbook"])
    title: str | None = Field(description="Display title; null when unset", examples=["Handbook"])
    metadata: dict[str, Any] = Field(description="Free-form metadata", examples=[{"lang": "id"}])
    created_at: datetime = Field(
        description="Creation time (UTC)", examples=["2026-11-15T09:00:00Z"]
    )
    updated_at: datetime = Field(
        description="Last change time (UTC)", examples=["2026-11-15T09:00:00Z"]
    )


def _respond(row: CollectionRead) -> CollectionResponse:
    return CollectionResponse(
        collection=row.external_key,
        title=row.title,
        metadata=row.metadata,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


@router.put(
    "/{collection}",
    summary="Create or update a collection",
    description=(
        "Creates the collection if it does not exist and otherwise updates it. Safe to "
        'repeat. Omitted fields keep their stored value; an explicit `"title": null` clears '
        "the title; `metadata` cannot be `null` (send `{}` to clear it). An empty body `{}` is "
        "valid.\n\n"
        f"**Auth.** {AUTH_NOTE}\n\n"
        f"**Namespace rules.** {ISOLATION_NOTE} Frozen namespaces still accept ingestion.\n\n"
        "**Side effects.** Writes one collection row.\n\n"
        "**Errors.** `404 namespace_not_found`, `409 namespace_purging`, `422 validation_error`."
    ),
    response_model=CollectionResponse,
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
async def put_collection(
    namespace: ExternalKey,
    collection: ExternalKey,
    client_app: Annotated[ClientApp, Depends(require_client_app)],
    documents: Annotated[DocumentOperations, Depends(get_documents)],
    body: CollectionUpsert | None = None,
) -> CollectionResponse:
    data = body if body is not None else CollectionUpsert()
    return _respond(await documents.put_collection(client_app.id, namespace, collection, data))


@router.delete(
    "/{collection}",
    summary="Delete a collection",
    description=(
        "Hard-deletes the collection with its documents, chunks, topics, and file records. "
        "Usage records are kept. Stored files are removed asynchronously after the delete "
        "commits.\n\n"
        f"**Auth.** {AUTH_NOTE}\n\n"
        f"**Namespace rules.** {ISOLATION_NOTE} Deletes are allowed on frozen namespaces.\n\n"
        "**Side effects.** Queues deletion of the collection's stored files.\n\n"
        "**Errors.** `404 namespace_not_found` or `collection_not_found`, "
        "`409 namespace_purging`."
    ),
    status_code=status.HTTP_204_NO_CONTENT,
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
async def delete_collection(
    namespace: ExternalKey,
    collection: ExternalKey,
    client_app: Annotated[ClientApp, Depends(require_client_app)],
    documents: Annotated[DocumentOperations, Depends(get_documents)],
) -> Response:
    await documents.delete_collection(client_app.id, namespace, collection)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
