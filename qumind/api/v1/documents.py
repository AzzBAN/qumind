"""``/v1/namespaces/{namespace}/collections/{collection}/documents``: upsert and delete."""

from typing import Annotated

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
from qumind.core.documents.schemas import (
    DocumentOutcome,
    DocumentStatus,
    DocumentUpsert,
    DocumentUpsertResult,
)

router = APIRouter(
    prefix="/namespaces/{namespace}/collections/{collection}/documents", tags=["documents"]
)

_NOT_FOUND = error(
    "`namespace_not_found` (no such namespace for this client app, including other client apps' "
    "namespaces and namespaces being deleted), `collection_not_found`, or `document_not_found`"
)
_PURGING = error("`namespace_purging`: the namespace is being deleted; retry later")
_INVALID = invalid(
    "`validation_error`: a key or body field is missing, malformed, or not allowed (for "
    "example `null` for `content`, `path`, or `metadata`, or an unknown `content_type`)"
)
_DOCUMENT_TOO_LARGE = error(
    "`payload_too_large` (request body over the limit) or `document_too_large` (inline "
    "`content` over the configured document size)"
)


class DocumentPutResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    document: str = Field(description="The client-supplied document key", examples=["unit-1"])
    status: DocumentStatus = Field(
        description="Indexing status after this request: `pending`, `indexed`, or `failed`",
        examples=["pending"],
    )
    outcome: DocumentOutcome = Field(
        description=(
            "What the request did: `created`, `content_changed`, `reindex_queued`, "
            "`metadata_changed`, `unchanged`, `stale_ignored`, or `fetch_queued` (a URL fetch "
            "was queued). Extensible: new values may be added, so clients must tolerate "
            "values they do not know"
        ),
        examples=["created"],
    )


def to_put_response(result: DocumentUpsertResult) -> DocumentPutResponse:
    return DocumentPutResponse(
        document=result.document_key, status=result.status, outcome=result.outcome
    )


@router.put(
    "/{document}",
    summary="Create or update a document",
    description=(
        "Idempotent upsert of a document's inline content, path, title, metadata, and "
        "`source_updated_at`. Indexing runs asynchronously: a changed document is re-indexed "
        "in the background while the previous version keeps being served.\n\n"
        "**Omitted vs `null`.** An omitted field keeps its stored value. An explicit "
        '`"title": null` clears the title. `content`, `path`, and `metadata` cannot be '
        "`null` (`422`); send `[]` or `{}` to clear `path` or `metadata`. A request without "
        "`content` leaves the current content as it is.\n\n"
        "**Outcome.** `stale_ignored` for an older `source_updated_at`; `created`; "
        "`content_changed`; `reindex_queued` (content unchanged but the document is `failed` "
        "or not yet indexed, so indexing is queued again); `metadata_changed`; `unchanged`. "
        "The `outcome` and `index_error.code` values are extensible.\n\n"
        f"**Auth.** {AUTH_NOTE}\n\n"
        f"**Namespace rules.** {ISOLATION_NOTE} Frozen namespaces still accept ingestion.\n\n"
        "**Side effects.** Stores new inline content as an immutable original file, and queues "
        "an indexing task after commit (repeated requests for the same version coalesce into "
        "one task).\n\n"
        "**Errors.** `404 namespace_not_found` or `collection_not_found`, "
        "`409 namespace_purging`, `413 document_too_large`, `422 validation_error`."
    ),
    response_model=DocumentPutResponse,
    responses={
        400: BAD_REQUEST,
        401: UNAUTHORIZED,
        404: _NOT_FOUND,
        409: _PURGING,
        413: _DOCUMENT_TOO_LARGE,
        422: _INVALID,
        500: INTERNAL,
    },
)
async def put_document(
    namespace: ExternalKey,
    collection: ExternalKey,
    document: ExternalKey,
    body: DocumentUpsert,
    client_app: Annotated[ClientApp, Depends(require_client_app)],
    documents: Annotated[DocumentOperations, Depends(get_documents)],
) -> DocumentPutResponse:
    result = await documents.put_document(client_app.id, namespace, collection, document, body)
    return to_put_response(result)


@router.delete(
    "/{document}",
    summary="Delete a document",
    description=(
        "Hard-deletes the document with its chunks, topic links, and file records. Usage "
        "records are kept. Stored files are removed asynchronously after the delete "
        "commits.\n\n"
        f"**Auth.** {AUTH_NOTE}\n\n"
        f"**Namespace rules.** {ISOLATION_NOTE} Deletes are allowed on frozen namespaces.\n\n"
        "**Side effects.** Queues deletion of the document's stored files.\n\n"
        "**Errors.** `404 namespace_not_found`, `collection_not_found` or "
        "`document_not_found`, `409 namespace_purging`."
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
async def delete_document(
    namespace: ExternalKey,
    collection: ExternalKey,
    document: ExternalKey,
    client_app: Annotated[ClientApp, Depends(require_client_app)],
    documents: Annotated[DocumentOperations, Depends(get_documents)],
) -> Response:
    await documents.delete_document(client_app.id, namespace, collection, document)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
