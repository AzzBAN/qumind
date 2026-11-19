"""Domain exceptions. HTTP mapping lives only in ``api/errors.py``."""

from collections.abc import Mapping
from typing import ClassVar, Final

INPUT_SCHEMA_INVALID_REASON: Final = "input_schema_invalid"


class QumindError(Exception):
    """Base domain error with a stable snake_case ``code`` and a client-safe message."""

    code: ClassVar[str] = "internal_error"
    default_message: ClassVar[str] = "An internal error occurred"

    def __init__(
        self, message: str | None = None, *, data: Mapping[str, object] | None = None
    ) -> None:
        self.message = message or self.default_message
        self.data: Mapping[str, object] = dict(data) if data else {}
        super().__init__(self.message)


class NotFoundError(QumindError):
    code = "not_found"
    default_message = "Resource not found"


class ConflictError(QumindError):
    code = "conflict"
    default_message = "The request conflicts with the current state"


class InvalidInputError(QumindError):
    code = "invalid_input"
    default_message = "The request is invalid"


class InvalidRequestError(InvalidInputError):
    """A request breaks a rule or limit (422 ``validation_error``).

    ``data["reason"]`` is the stable detail; ``data`` carries any further structured fields.
    Shared by every sync route that validates beyond the body schema.
    """

    code = "validation_error"
    default_message = "The request failed validation"

    def __init__(self, reason: str, *, data: Mapping[str, object] | None = None) -> None:
        super().__init__(data={"reason": reason, **(data or {})})


class PayloadTooLargeError(QumindError):
    """An input exceeds a configured size limit (HTTP 413; never truncated, D19)."""

    code = "payload_too_large"
    default_message = "The request is too large"


class ConfigurationError(QumindError):
    code = "configuration_error"
    default_message = "The service is misconfigured"


class QueueUnavailable(QumindError):  # noqa: N818  # mirrors NamespaceNotFound naming
    """The queue backend could not take a task (callers log it; a sweeper re-enqueues)."""

    code = "queue_unavailable"
    default_message = "The task queue is unavailable"
