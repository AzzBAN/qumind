"""Topic domain errors. Messages and ``data`` are client-safe: never document text."""

from typing import ClassVar, Literal

from qumind.core.errors import QumindError

type ExtractionFailure = Literal["no_chunks", "invalid_chunks", "too_few_topics"]


class TopicExtractionFailed(QumindError):  # noqa: N818  # name mirrors its stable code
    """Topics could not be extracted from a document.

    Raised while indexing; the indexing run records ``code`` as the document's ``index_error``.
    Model-side failures (``StructuredOutputError``, ``ModelUnavailable``) propagate unchanged.
    """

    code: ClassVar[str] = "topic_extraction_failed"
    default_message: ClassVar[str] = "Topics could not be extracted from the document"

    def __init__(self, *, reason: ExtractionFailure) -> None:
        super().__init__(data={"reason": reason})
