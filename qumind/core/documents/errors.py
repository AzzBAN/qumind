"""Document domain errors. HTTP mapping lives in ``api/errors.py`` only."""

from qumind.core.errors import InvalidInputError, NotFoundError, PayloadTooLargeError, QumindError


class CollectionNotFound(NotFoundError):  # noqa: N818  # mirrors NamespaceNotFound naming
    code = "collection_not_found"
    default_message = "Collection not found"


class DocumentNotFound(NotFoundError):  # noqa: N818
    code = "document_not_found"
    default_message = "Document not found"


class DocumentTooLarge(PayloadTooLargeError):  # noqa: N818
    """Inline content over ``max_document_bytes`` (D19): rejected, never truncated."""

    code = "document_too_large"
    default_message = "The document is too large"


class FileTooLarge(PayloadTooLargeError):  # noqa: N818
    """An uploaded file over ``max_file_bytes`` (D19): rejected, never truncated."""

    code = "file_too_large"
    default_message = "The file is too large"


class EmptyFile(InvalidInputError):  # noqa: N818
    """An uploaded file with no bytes can't be a content source."""

    code = "empty_file"
    default_message = "The file is empty"


class NonFiniteEmbedding(InvalidInputError):  # noqa: N818
    """A chunk embedding holds NaN or +/-inf: rejected before any write. ``data`` names only
    the chunk ordinal, never vector contents."""

    code = "embedding_not_finite"
    default_message = "An embedding contains invalid values"

    def __init__(self, *, ordinal: int) -> None:
        super().__init__(data={"ordinal": ordinal})
        self.ordinal = ordinal


class InvalidFetchUrl(InvalidInputError):  # noqa: N818
    """The URL can never be fetched (not HTTPS, userinfo, a blocked host or port, too long).

    Carries no reason and never the URL: it may hold a signature.
    """

    code = "invalid_fetch_url"
    default_message = "The URL is not valid"


class FileStoreWriteFailed(QumindError):  # noqa: N818  # name mirrors its stable code
    """The object store refused a write while a fetched source was being stored.

    Raised by ``ContentSources`` for the store write only (never for database I/O), so a
    caller can retry it. Carries no path or exception text.
    """

    code = "file_store_write_failed"
    default_message = "The file could not be stored"
