"""Topic domain errors. Messages and ``data`` are client-safe: never document text."""

from typing import ClassVar, Literal

from qumind.core.errors import InvalidInputError, NotFoundError, QumindError

type ExtractionFailure = Literal["no_chunks", "invalid_chunks", "too_few_topics"]
type MergeRejection = Literal["same_topic", "different_collection", "different_embedding_model"]


class TopicExtractionFailed(QumindError):  # noqa: N818  # name mirrors its stable code
    """Topics could not be extracted from a document.

    Raised while indexing; the indexing run records ``code`` as the document's ``index_error``.
    Model-side failures (``StructuredOutputError``, ``ModelUnavailable``) propagate unchanged.
    """

    code: ClassVar[str] = "topic_extraction_failed"
    default_message: ClassVar[str] = "Topics could not be extracted from the document"

    def __init__(self, *, reason: ExtractionFailure) -> None:
        super().__init__(data={"reason": reason})


class TopicNotFound(NotFoundError):  # noqa: N818  # mirrors DocumentNotFound naming
    """A canonical topic ID is not in this namespace (another namespace looks the same)."""

    code: ClassVar[str] = "topic_not_found"
    default_message: ClassVar[str] = "Topic not found"


class InvalidTopicMerge(InvalidInputError):  # noqa: N818  # name mirrors its stable code
    """Two topics can only merge within one collection and one embedding model."""

    code: ClassVar[str] = "invalid_topic_merge"
    default_message: ClassVar[str] = "These topics cannot be merged"

    def __init__(self, *, reason: MergeRejection) -> None:
        super().__init__(data={"reason": reason})


class NonFiniteTopicEmbedding(InvalidInputError):  # noqa: N818  # mirrors NonFiniteEmbedding
    """A topic embedding holds NaN or +/-inf: rejected before any write. Fails the document,
    like a non-finite chunk embedding, and shares its stable code."""

    code: ClassVar[str] = "embedding_not_finite"
    default_message: ClassVar[str] = "An embedding contains invalid values"
