"""Ingestion domain errors. Messages and ``data`` are client-safe: never document text."""

from collections.abc import Sequence
from enum import StrEnum
from typing import Any, ClassVar, Literal

from qumind.core.errors import QumindError

type UnreadableReason = Literal["invalid_encoding", "corrupt", "encrypted"]


class UnsupportedMediaType(QumindError):  # noqa: N818  # name mirrors its stable code
    """The media type is not on the parser allow-list (A8: ``415`` at the API)."""

    code: ClassVar[str] = "unsupported_media_type"
    default_message: ClassVar[str] = "This file type is not supported"

    def __init__(self, *, supported: Sequence[str]) -> None:
        super().__init__(data={"supported": list(supported)})


class DocumentParseError(QumindError):
    """Content of a supported type that can't be turned into text.

    Raised while indexing; the indexing run records ``code`` as the document's ``index_error``.
    """

    code: ClassVar[str] = "document_parse_failed"
    default_message: ClassVar[str] = "The document could not be read"


class NoExtractableText(DocumentParseError):  # noqa: N818  # name mirrors its stable code
    """The document parsed but holds no text, e.g. a scanned PDF without a text layer (B2)."""

    code: ClassVar[str] = "no_extractable_text"
    default_message: ClassVar[str] = "The document contains no extractable text"

    def __init__(self, media_type: str, *, page_count: int | None = None) -> None:
        data: dict[str, object] = {"media_type": media_type}
        if page_count is not None:
            data["page_count"] = page_count
        super().__init__(data=data)


class DocumentUnreadable(DocumentParseError):  # noqa: N818  # name mirrors its stable code
    """The bytes are not a readable document of the declared type."""

    code: ClassVar[str] = "document_unreadable"
    default_message: ClassVar[str] = "The document could not be read"

    def __init__(self, media_type: str, *, reason: UnreadableReason) -> None:
        super().__init__(data={"media_type": media_type, "reason": reason})


class TooManyChunks(QumindError):  # noqa: N818  # name mirrors its stable code
    """The document needs more chunks than the configured limit (D19). Never truncated.

    Raised while indexing; the indexing run records ``code`` as the document's ``index_error``.
    """

    code: ClassVar[str] = "too_many_chunks"
    default_message: ClassVar[str] = "The document is too large to index"

    def __init__(self, *, max_chunks: int) -> None:
        super().__init__(data={"max_chunks": max_chunks})


class SourceUnavailable(QumindError):  # noqa: N818  # name mirrors its stable code
    """The stored bytes for the content hash being indexed are missing or do not match it (D25).

    Raised while indexing; the indexing run records ``code`` as the document's ``index_error``.
    """

    code: ClassVar[str] = "source_unavailable"
    default_message: ClassVar[str] = "The document source is unavailable"


class FetchReason(StrEnum):
    """Why a fetch failed or should be retried. A fixed vocabulary: never a host, address, or
    exception text."""

    DNS_FAILED = "dns_failed"
    CONNECT_FAILED = "connect_failed"
    CONNECTION_LOST = "connection_lost"
    TIMEOUT = "timeout"
    HTTP_STATUS = "http_status"
    TOO_MANY_REDIRECTS = "too_many_redirects"
    INVALID_REDIRECT = "invalid_redirect"
    CONTENT_ENCODING = "content_encoding"
    TLS_ERROR = "tls_error"
    PROTOCOL_ERROR = "protocol_error"
    STORAGE_FAILED = "storage_failed"  # the file store refused the bytes on the final attempt
    EXPIRED = "expired"  # still pending past the sweeper's expiry age


def _fetch_data(reason: FetchReason, http_status: int | None) -> dict[str, object]:
    data: dict[str, object] = {"reason": reason.value}
    if http_status is not None:
        data["http_status"] = http_status
    return data


class FetchBlocked(QumindError):  # noqa: N818  # name mirrors its stable code
    """The URL, a redirect hop, or a resolved address is not a permitted public target (D30).

    Carries no reason, host, or address: which check refused it is logged, never returned.
    """

    code: ClassVar[str] = "fetch_blocked"
    default_message: ClassVar[str] = "The URL is not allowed"


class FetchFailed(QumindError):  # noqa: N818  # name mirrors its stable code
    """The fetch failed in a way a retry will not fix (bad status, TLS, redirects, encoding)."""

    code: ClassVar[str] = "fetch_failed"
    default_message: ClassVar[str] = "The file could not be fetched"

    def __init__(self, reason: FetchReason, *, http_status: int | None = None) -> None:
        self.reason = reason
        self.http_status = http_status
        super().__init__(data=_fetch_data(reason, http_status))


class FetchTransient(QumindError):  # noqa: N818  # name mirrors its stable code
    """The fetch failed in a way that may succeed later (DNS, timeouts, 5xx, dropped body).

    Not returned to a client as is: the fetch task parks with ``reason`` and retries.
    """

    code: ClassVar[str] = "fetch_transient"
    default_message: ClassVar[str] = "The file could not be fetched right now"

    def __init__(self, reason: FetchReason, *, http_status: int | None = None) -> None:
        self.reason = reason
        self.http_status = http_status
        super().__init__(data=_fetch_data(reason, http_status))


def index_error_payload(error: QumindError) -> dict[str, Any]:
    """The ``document.index_error`` value: stable code, generic message, and the error's own
    client-safe ``data``. Never document text, a URL, a host, or exception text.
    """
    value: dict[str, Any] = {"code": error.code, "message": error.message}
    if error.data:
        value["data"] = dict(error.data)
    return value
