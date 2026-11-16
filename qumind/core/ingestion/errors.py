"""Ingestion domain errors. Messages and ``data`` are client-safe: never document text."""

from collections.abc import Sequence
from typing import ClassVar, Literal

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
