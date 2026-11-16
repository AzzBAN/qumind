"""Gateway domain errors. Messages are client-safe: never server bodies, prompts, or URLs."""

from enum import StrEnum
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


class DimensionSource(StrEnum):
    """What disagreed with the configured embedding size."""

    MODEL = "model"
    DATABASE = "database"


class EmbeddingDimensionMismatch(ConfigurationError):  # noqa: N818  # parallels ModelUnavailable
    """Vector sizes disagree: the embedder's output or the ``chunk.embedding`` column vs the
    configured ``QUMIND_EMBEDDING_DIMENSIONS`` (plan B3). A deployment fault, never retried.

    ``source`` names what disagreed with ``expected``: ``model`` (the embedder's output) or
    ``database`` (the column; ``actual`` is ``None`` when it is missing or unsized). ``data``
    never names the model or the server.
    """

    code: ClassVar[str] = "embedding_dimension_mismatch"
    default_message: ClassVar[str] = "The embedding model does not match the configured size"

    def __init__(self, *, expected: int, actual: int | None, source: DimensionSource) -> None:
        super().__init__(
            data={
                "role": ModelRole.EMBEDDER.value,
                "expected": expected,
                "actual": actual,
                "source": source.value,
            }
        )
        self.expected = expected
        self.actual = actual
        self.source = source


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


class PromptError(QumindError):
    """A prompt file or render failed. Always an engine fault (shipped files, caller bug),
    never client input, so it maps to a 500. ``data`` holds names and fixed reason codes
    only: never template text, variable values, or source text.
    """

    code: ClassVar[str] = "prompt_error"
    default_message: ClassVar[str] = "A prompt could not be prepared"


class PromptNotFound(PromptError):  # noqa: N818  # parallels ModelUnavailable
    code: ClassVar[str] = "prompt_not_found"

    def __init__(self, name: str, version: int | None = None) -> None:
        data: dict[str, object] = {"name": name}
        if version is not None:
            data["version"] = version
        super().__init__(data=data)


class PromptFileInvalid(PromptError):  # noqa: N818  # parallels ModelUnavailable
    """A prompt file is misnamed, lacks a valid front-matter ``version``, or won't compile."""

    code: ClassVar[str] = "prompt_file_invalid"

    def __init__(self, file: str, *, reason: str) -> None:
        super().__init__(data={"file": file, "reason": reason})
        self.reason = reason


class PromptVariableMissing(PromptError):  # noqa: N818  # parallels ModelUnavailable
    code: ClassVar[str] = "prompt_variable_missing"

    def __init__(self, name: str, version: int, *, missing: list[str]) -> None:
        super().__init__(data={"name": name, "version": version, "missing": missing})


class PromptRenderError(PromptError):
    """Rendering failed for another reason: unexpected or reserved variables, a sandbox
    violation, or a template that dropped, duplicated, or altered the source blocks.
    """

    code: ClassVar[str] = "prompt_render_failed"

    def __init__(self, name: str, version: int, *, reason: str) -> None:
        super().__init__(data={"name": name, "version": version, "reason": reason})
        self.reason = reason


class SourceBlockInvalid(PromptError):  # noqa: N818  # parallels ModelUnavailable
    """Source blocks can't be built: no sources, or an invalid or duplicate source id."""

    code: ClassVar[str] = "source_block_invalid"

    def __init__(self, *, reason: str) -> None:
        super().__init__(data={"reason": reason})
        self.reason = reason
