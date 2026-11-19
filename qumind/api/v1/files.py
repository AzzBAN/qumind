"""``/v1/namespaces/{namespace}/collections/{collection}/documents/{document}/files``: upload."""

from typing import Annotated

from fastapi import APIRouter, Depends, File, UploadFile
from pydantic import BaseModel, ConfigDict, Field

from qumind.api.deps import DocumentOperations, get_documents, require_client_app
from qumind.api.v1.documents import DocumentPutResponse, to_put_response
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
from qumind.core.ingestion.parsers import SUPPORTED_MEDIA_TYPES

router = APIRouter(
    prefix="/namespaces/{namespace}/collections/{collection}/documents", tags=["documents"]
)

_NOT_FOUND = error(
    "`namespace_not_found` (no such namespace for this client app, including other client apps' "
    "namespaces and namespaces being deleted), `collection_not_found`, or `document_not_found`"
)
_PURGING = error("`namespace_purging`: the namespace is being deleted; retry later")
_TOO_LARGE = error(
    "`payload_too_large` (request body over the limit) or `file_too_large` (the file is over "
    "the configured file size)"
)
_UNSUPPORTED = error(
    "`unsupported_media_type`: the file's media type is not supported; `data.supported` lists "
    "the accepted types"
)
_INVALID = invalid(
    "`validation_error` (the `file` field is missing) or `empty_file` (the file has no bytes)"
)
_INVALID_FETCH = invalid(
    "`validation_error` (the `url` field is missing, over 2048 characters, or an unknown field "
    "was sent) or `invalid_fetch_url` (the URL can never be fetched: not HTTPS, has credentials, "
    "names a local or private address, or uses a port that is not allowed)"
)
MAX_FETCH_URL_LENGTH = 2048
_MEDIA_TYPES = ", ".join(f"`{m}`" for m in SUPPORTED_MEDIA_TYPES)


@router.post(
    "/{document}/files",
    summary="Upload a file as a document's content",
    description=(
        "Attaches an uploaded file as the document's content source, replacing the current "
        "one. Send `multipart/form-data` with one `file` part; its own `Content-Type` selects "
        f"the parser and must be one of {_MEDIA_TYPES}. The document must already exist "
        "(create it with `PUT` and no `content`). Indexing runs asynchronously, and the "
        "previous version keeps being served until it finishes.\n\n"
        "**Outcome.** `content_changed` for new bytes; `unchanged` when the bytes equal the "
        "current content (nothing is stored); `reindex_queued` when they equal the current "
        "content but the document is `failed` or not yet indexed. The `outcome` values are "
        "extensible.\n\n"
        f"**Auth.** {AUTH_NOTE}\n\n"
        f"**Namespace rules.** {ISOLATION_NOTE} Frozen namespaces still accept uploads.\n\n"
        "**Side effects.** Stores the file as an immutable original and queues an indexing task "
        "after commit. The replaced original, if any, is kept until the document or collection "
        "is deleted. Files over the size limit are rejected, never truncated.\n\n"
        "**Errors.** `400 malformed_request`, `404 namespace_not_found`, `collection_not_found` "
        "or `document_not_found`, `409 namespace_purging`, `413 file_too_large`, "
        "`415 unsupported_media_type`, `422 validation_error` or `empty_file`."
    ),
    response_model=DocumentPutResponse,
    responses={
        400: BAD_REQUEST,
        401: UNAUTHORIZED,
        404: _NOT_FOUND,
        409: _PURGING,
        413: _TOO_LARGE,
        415: _UNSUPPORTED,
        422: _INVALID,
        500: INTERNAL,
    },
)
async def attach_file(
    namespace: ExternalKey,
    collection: ExternalKey,
    document: ExternalKey,
    file: Annotated[UploadFile, File(description="The file to store and index")],
    client_app: Annotated[ClientApp, Depends(require_client_app)],
    documents: Annotated[DocumentOperations, Depends(get_documents)],
) -> DocumentPutResponse:
    # The body is already capped by the request-size middleware; the service enforces the
    # file limit and the command layer the media-type allow-list.
    data = await file.read()
    result = await documents.attach_file(
        client_app.id,
        namespace,
        collection,
        document,
        data=data,
        content_type=file.content_type or "",
    )
    return to_put_response(result)


class FetchFileRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    url: str = Field(
        max_length=MAX_FETCH_URL_LENGTH,
        description=(
            "HTTPS URL of the file to fetch. It may carry a signature in its query string; it "
            "is stored for the fetch and never returned"
        ),
        examples=["https://files.example.com/handbook.pdf?X-Signature=abc123"],
    )


@router.post(
    "/{document}/files/fetch",
    summary="Fetch a file from a URL as a document's content",
    description=(
        "Makes an HTTPS URL the document's content source, replacing the current one. Qumind "
        "downloads the file once, in the background, with the same parsers and size limit as "
        "an upload; this request only validates the URL and queues the download. The document "
        "must already exist (create it with `PUT` and no `content`). It becomes `pending` and "
        "the previously indexed version keeps being served until the new one is indexed. "
        "Posting the same URL again while its fetch is still pending queues nothing new.\n\n"
        "**Outcome.** `fetch_queued`. The `outcome` values are extensible: clients must "
        "tolerate values they do not know.\n\n"
        f"**Auth.** {AUTH_NOTE}\n\n"
        f"**Namespace rules.** {ISOLATION_NOTE} Frozen namespaces still accept fetches; a "
        "namespace being deleted is `404`, like on any route.\n\n"
        "**Side effects.** Stores the URL on a pending source record and queues the fetch task "
        "after commit. The URL is never returned, logged, or put in an error; its query string "
        "is dropped once the file is stored. Nothing is downloaded during this request, so "
        "unreachable hosts are not reported here.\n\n"
        "**Failures that appear later.** If the download fails, the document becomes `failed` "
        "and `index_error.code` is `fetch_blocked` (the URL or a redirect resolved to a "
        "disallowed target), `fetch_failed` (with `data.reason` such as `http_status`, "
        "`too_many_redirects`, `invalid_redirect`, `content_encoding`, `tls_error`, "
        "`protocol_error`, or `dns_failed`, `connect_failed`, `connection_lost`, `timeout` "
        "after retries, and `data.http_status` when relevant), `file_too_large`, `empty_file`, "
        "or `unsupported_media_type`. Sending the same document `PUT` without `content` queues "
        "the fetch again.\n\n"
        "**Errors.** `400 malformed_request`, `401 invalid_api_key`, `404 namespace_not_found`, "
        "`collection_not_found` or `document_not_found`, `409 namespace_purging`, "
        "`413 payload_too_large`, `422 validation_error` or `invalid_fetch_url`."
    ),
    response_model=DocumentPutResponse,
    responses={
        400: BAD_REQUEST,
        401: UNAUTHORIZED,
        404: _NOT_FOUND,
        409: _PURGING,
        413: TOO_LARGE,
        422: _INVALID_FETCH,
        500: INTERNAL,
    },
)
async def fetch_file(
    namespace: ExternalKey,
    collection: ExternalKey,
    document: ExternalKey,
    body: FetchFileRequest,
    client_app: Annotated[ClientApp, Depends(require_client_app)],
    documents: Annotated[DocumentOperations, Depends(get_documents)],
) -> DocumentPutResponse:
    result = await documents.request_fetch(client_app.id, namespace, collection, document, body.url)
    return to_put_response(result)
