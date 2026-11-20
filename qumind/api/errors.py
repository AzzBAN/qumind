"""Error envelope and the only place domain exceptions are mapped to HTTP."""

import re
from collections.abc import Mapping
from datetime import UTC, datetime
from http import HTTPStatus
from typing import Any, Final

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from qumind.api.ratelimit import RateLimited
from qumind.core.auth.errors import InvalidApiKey
from qumind.core.config import Env, Settings
from qumind.core.errors import (
    ConflictError,
    InvalidInputError,
    NotFoundError,
    PayloadTooLargeError,
    QumindError,
)
from qumind.core.ingestion.errors import UnsupportedMediaType
from qumind.core.jobs.errors import INPUT_SCHEMA_INVALID_REASON, InvalidJobInput, UnknownPipeline
from qumind.core.llm.errors import ModelUnavailable
from qumind.core.observability import get_logger

REQUEST_ID_HEADER = "X-Request-Id"
INTERNAL_ERROR_MESSAGE = "An internal error occurred"
MODEL_UNAVAILABLE_RETRY_AFTER_S: Final = 5
JSON_INVALID_TYPE = "json_invalid"
UNION_TAG_INVALID_TYPE = "union_tag_invalid"  # several pipelines installed
LITERAL_ERROR_TYPE = "literal_error"  # one pipeline installed: its name is a Literal
_JOB_SUBMISSION_PATH = re.compile(r"^/v1/namespaces/[^/]+/jobs$")
_BODY_LOC_DEPTH = 3  # ("body", <pipeline variant>, "input", ...) or ("body", "input", ...)

# Ordered: first match wins, so subclasses must precede their bases.
_STATUS_BY_ERROR: tuple[tuple[type[QumindError], int], ...] = (
    (InvalidApiKey, HTTPStatus.UNAUTHORIZED),
    (RateLimited, HTTPStatus.TOO_MANY_REQUESTS),
    (UnsupportedMediaType, HTTPStatus.UNSUPPORTED_MEDIA_TYPE),
    (NotFoundError, HTTPStatus.NOT_FOUND),
    (ConflictError, HTTPStatus.CONFLICT),
    (PayloadTooLargeError, HTTPStatus.REQUEST_ENTITY_TOO_LARGE),
    (InvalidInputError, HTTPStatus.UNPROCESSABLE_ENTITY),
    (ModelUnavailable, HTTPStatus.SERVICE_UNAVAILABLE),
)

_HTTP_ERRORS: Mapping[int, tuple[str, str]] = {
    HTTPStatus.BAD_REQUEST: ("malformed_request", "The request is malformed"),
    HTTPStatus.UNAUTHORIZED: ("invalid_api_key", "The API key is missing or invalid"),
    HTTPStatus.NOT_FOUND: ("not_found", "Resource not found"),
    HTTPStatus.METHOD_NOT_ALLOWED: ("method_not_allowed", "Method not allowed"),
    HTTPStatus.REQUEST_ENTITY_TOO_LARGE: ("payload_too_large", "The request body is too large"),
    HTTPStatus.UNSUPPORTED_MEDIA_TYPE: ("unsupported_media_type", "Unsupported media type"),
    HTTPStatus.TOO_MANY_REQUESTS: ("rate_limited", "Too many requests"),
}


class PayloadTooLarge(StarletteHTTPException):
    """Raised while streaming a body past the limit (an HTTPException so FastAPI re-raises it)."""

    def __init__(self) -> None:
        super().__init__(status_code=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)


class ErrorEnvelope(BaseModel):
    """Every error response body."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: str = Field(description="Stable snake_case error code", examples=["namespace_frozen"])
    message: str = Field(
        description="Client-safe sentence",
        examples=["This namespace is frozen and cannot run jobs"],
    )
    system_message: str | None = Field(
        default=None, description="Diagnostic detail; omitted when QUMIND_ENV is production"
    )
    data: Mapping[str, object] | None = Field(default=None, description="Structured detail")
    server_time: datetime = Field(description="Server time, UTC", examples=["2026-11-15T10:00:00Z"])


def error_response(
    settings: Settings,
    *,
    status: int,
    code: str,
    message: str,
    system_message: str | None = None,
    data: Mapping[str, object] | None = None,
    request_id: str | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    envelope = ErrorEnvelope(
        code=code,
        message=message,
        system_message=system_message if settings.env is not Env.PRODUCTION else None,
        data=data or None,
        server_time=datetime.now(UTC),
    )
    out = dict(headers or {})
    if request_id:
        out[REQUEST_ID_HEADER] = request_id
    return JSONResponse(
        envelope.model_dump(mode="json", exclude_none=True), status_code=status, headers=out
    )


def _request_id(request: Request) -> str | None:
    value: object = request.scope.get("state", {}).get("request_id")
    return value if isinstance(value, str) else None


def _status_for(exc: QumindError) -> int:
    for error_type, status in _STATUS_BY_ERROR:
        if isinstance(exc, error_type):
            return status
    return HTTPStatus.INTERNAL_SERVER_ERROR


def _error_headers(exc: QumindError, status: int) -> dict[str, str] | None:
    if status == HTTPStatus.UNAUTHORIZED:
        return {"WWW-Authenticate": "Bearer"}
    if isinstance(exc, RateLimited):
        return {"Retry-After": str(exc.retry_after_s)}
    if isinstance(exc, ModelUnavailable):
        return {"Retry-After": str(MODEL_UNAVAILABLE_RETRY_AFTER_S)}
    return None


def _validation_errors(exc: RequestValidationError) -> list[dict[str, Any]]:
    # Only location, type and the library message; never the submitted input value.
    return [{"loc": list(e["loc"]), "type": e["type"], "message": e["msg"]} for e in exc.errors()]


def _is_unknown_pipeline(error: Mapping[str, Any]) -> bool:
    """Only the envelope's own ``pipeline`` tag: a union or literal nested in ``input`` has a
    longer location and stays an input error."""
    loc = tuple(error["loc"])
    if error["type"] == UNION_TAG_INVALID_TYPE:
        return loc == ("body",)
    return error["type"] == LITERAL_ERROR_TYPE and loc == ("body", "pipeline")


def _job_input_errors(exc: RequestValidationError) -> list[dict[str, Any]] | None:
    """Errors under a job body's ``input``, relative to it; ``None`` if any lies elsewhere."""
    relative: list[dict[str, Any]] = []
    for e in exc.errors():
        loc = list(e["loc"])
        if "input" not in loc[1:_BODY_LOC_DEPTH]:
            return None
        rest = loc[loc.index("input") + 1 :]
        relative.append({"loc": rest, "type": e["type"], "message": e["msg"]})
    return relative


def _job_submission_error(request: Request, exc: RequestValidationError) -> QumindError | None:
    """Job bodies report pipeline-input faults as ``invalid_job_input`` and an unnamed pipeline
    as ``unknown_pipeline`` (spec §6.7, D19), instead of the generic ``validation_error``."""
    if request.method != "POST" or not _JOB_SUBMISSION_PATH.match(request.url.path):
        return None
    if any(_is_unknown_pipeline(e) for e in exc.errors()):
        return UnknownPipeline()
    input_errors = _job_input_errors(exc)
    if input_errors:
        return InvalidJobInput(data={"reason": INPUT_SCHEMA_INVALID_REASON, "errors": input_errors})
    return None


def register_exception_handlers(app: FastAPI, settings: Settings) -> None:
    log = get_logger("qumind.api")

    async def handle_domain(request: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, QumindError)  # noqa: S101  # narrowing for mypy
        status = _status_for(exc)
        if status == HTTPStatus.INTERNAL_SERVER_ERROR:
            log.error("domain_error", code=exc.code, error_type=type(exc).__name__)
            message, data = INTERNAL_ERROR_MESSAGE, None
            code = QumindError.code
        else:
            if status >= HTTPStatus.INTERNAL_SERVER_ERROR:
                log.warning("domain_error", code=exc.code, error_type=type(exc).__name__)
            message, data, code = exc.message, exc.data, exc.code
        headers = _error_headers(exc, status)
        return error_response(
            settings,
            status=status,
            code=code,
            message=message,
            system_message=f"{type(exc).__name__}: {exc.code}",
            data=data,
            request_id=_request_id(request),
            headers=headers,
        )

    async def handle_http(request: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, StarletteHTTPException)  # noqa: S101  # narrowing for mypy
        code, message = _HTTP_ERRORS.get(exc.status_code, ("http_error", "The request failed"))
        return error_response(
            settings,
            status=exc.status_code,
            code=code,
            message=message,
            system_message=str(exc.detail),
            request_id=_request_id(request),
            headers=exc.headers,
        )

    async def handle_validation(request: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, RequestValidationError)  # noqa: S101  # narrowing for mypy
        # D19: a body that cannot be parsed is 400; a parsed body that breaks a rule is 422.
        is_malformed = any(e["type"] == JSON_INVALID_TYPE for e in exc.errors())
        if is_malformed:
            return error_response(
                settings,
                status=HTTPStatus.BAD_REQUEST,
                code="malformed_request",
                message="The request body could not be parsed",
                request_id=_request_id(request),
            )
        job_error = _job_submission_error(request, exc)
        if job_error is not None:
            return await handle_domain(request, job_error)
        return error_response(
            settings,
            status=HTTPStatus.UNPROCESSABLE_ENTITY,
            code="validation_error",
            message="The request failed validation",
            data={"reason": INPUT_SCHEMA_INVALID_REASON, "errors": _validation_errors(exc)},
            request_id=_request_id(request),
        )

    async def handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        log.error("unhandled_error", error_type=type(exc).__name__, exc_info=exc)
        return error_response(
            settings,
            status=HTTPStatus.INTERNAL_SERVER_ERROR,
            code=QumindError.code,
            message=INTERNAL_ERROR_MESSAGE,
            system_message=f"{type(exc).__name__}: {exc}",
            request_id=_request_id(request),
        )

    app.add_exception_handler(QumindError, handle_domain)
    app.add_exception_handler(StarletteHTTPException, handle_http)
    app.add_exception_handler(RequestValidationError, handle_validation)
    app.add_exception_handler(Exception, handle_unexpected)
