"""Document domain errors. HTTP mapping lives in ``api/errors.py`` only."""

from qumind.core.errors import NotFoundError, PayloadTooLargeError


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
