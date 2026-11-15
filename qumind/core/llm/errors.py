"""Gateway domain errors. Messages are client-safe: never server bodies, prompts, or URLs."""

from typing import ClassVar

from qumind.core.config import ModelRole
from qumind.core.errors import ConfigurationError, QumindError


class ModelRoleNotConfigured(ConfigurationError):  # noqa: N818  # mirrors ModelUnavailable
    code: ClassVar[str] = "model_role_not_configured"
    default_message: ClassVar[str] = "A required model is not configured"

    def __init__(self, role: ModelRole) -> None:
        super().__init__(data={"role": role.value})
        self.role = role


class ModelUnavailable(QumindError):  # noqa: N818  # name fixed by the spec (model_unavailable)
    """Transient failures (timeouts, connection errors, 429, 5xx) persisted after all retries."""

    code: ClassVar[str] = "model_unavailable"
    default_message: ClassVar[str] = "The model service is temporarily unavailable"

    def __init__(self, role: ModelRole, *, attempts: int) -> None:
        super().__init__(data={"role": role.value, "attempts": attempts})
        self.role = role
        self.attempts = attempts


class ModelRequestRejected(QumindError):  # noqa: N818  # parallels ModelUnavailable
    """The server refused the request (4xx other than 429); retrying would not help."""

    code: ClassVar[str] = "model_request_rejected"
    default_message: ClassVar[str] = "The model service rejected the request"

    def __init__(self, role: ModelRole, *, status_code: int) -> None:
        super().__init__(data={"role": role.value})
        self.role = role
        self.status_code = status_code


class ModelResponseInvalid(QumindError):  # noqa: N818  # parallels ModelUnavailable
    """The server replied 2xx with a body that is not a valid OpenAI-compatible response."""

    code: ClassVar[str] = "model_response_invalid"
    default_message: ClassVar[str] = "The model service returned an invalid response"

    def __init__(self, role: ModelRole) -> None:
        super().__init__(data={"role": role.value})
        self.role = role


class StructuredOutputError(QumindError):
    """The reply never validated against the requested schema, after all repair attempts.

    A sibling of ``ModelResponseInvalid``, not a subclass: that one is a broken
    OpenAI-compatible wire body; this one is a well-formed reply whose content does not fit
    the caller's schema. Callers drop the item (spec §7); job runners never retry it.
    ``data`` holds only the role and attempt count; the validation details are logged by
    type and location, never with the model output.
    """

    code: ClassVar[str] = "structured_output_invalid"
    default_message: ClassVar[str] = "The model did not return output in the expected format"

    def __init__(self, role: ModelRole, *, attempts: int) -> None:
        super().__init__(data={"role": role.value, "attempts": attempts})
        self.role = role
        self.attempts = attempts
