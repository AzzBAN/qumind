"""Similarity domain errors. HTTP mapping lives in ``api/errors.py`` only."""

from typing import Final

from qumind.core.errors import InvalidRequestError

__all__ = [
    "MAX_PAIRS_TOO_LARGE_REASON",
    "TEXT_TOO_LONG_REASON",
    "TOO_MANY_TEXTS_REASON",
    "TOTAL_TOO_LARGE_REASON",
    "InvalidSimilarityRequest",
]

TOO_MANY_TEXTS_REASON: Final = "too_many_texts"
TEXT_TOO_LONG_REASON: Final = "text_too_long"
TOTAL_TOO_LARGE_REASON: Final = "total_too_large"
MAX_PAIRS_TOO_LARGE_REASON: Final = "max_pairs_too_large"


class InvalidSimilarityRequest(InvalidRequestError):  # noqa: N818  # mirrors InvalidRetrievalRequest
    """The similarity request exceeds a configured limit (422 ``validation_error``).

    ``data["reason"]`` is one of ``too_many_texts``, ``text_too_long``, ``total_too_large``,
    or ``max_pairs_too_large``. Numeric metadata and field names only; input text is never
    echoed.
    """

    default_message = "The similarity request is invalid"
