"""Error-response documentation shared by the ``/v1`` routers."""

from qumind.api.errors import ErrorEnvelope

AUTH_NOTE = "Requires `Authorization: Bearer <api key>`."
ISOLATION_NOTE = (
    "A namespace belonging to another client app is indistinguishable from a missing one "
    "(`404`, never `403`)."
)


def error(description: str) -> dict[str, object]:
    return {"model": ErrorEnvelope, "description": description}


VALIDATION_REASON_NOTE = (
    "Every `validation_error` carries `data.reason`; a body, path or query value that breaks "
    "the request schema gets `data.reason = input_schema_invalid` and lists `data.errors`."
)
JOB_INPUT_REASON_NOTE = (
    "Every `invalid_job_input` carries `data.reason`: `input_schema_invalid` (the `input` breaks "
    "the pipeline's schema; `data.errors` is relative to `input`), `collection_keys_empty`, "
    "`collection_keys_not_found`, or a reason of the pipeline. An envelope or path that breaks "
    "its schema is a `validation_error` with `data.reason = input_schema_invalid`. The reason "
    "set may grow, so tolerate new values."
)


def invalid(description: str, *, job: bool = False) -> dict[str, object]:
    """A 422 response description plus the shared note on ``data.reason`` (description only)."""
    note = f"{VALIDATION_REASON_NOTE} {JOB_INPUT_REASON_NOTE}" if job else VALIDATION_REASON_NOTE
    return error(f"{description}. {note}")


BAD_REQUEST = error("`malformed_request`: the request body is not parseable JSON")
UNAUTHORIZED = error("`invalid_api_key`: the Bearer API key is missing, malformed, or revoked")
TOO_LARGE = error("`payload_too_large`: the request body exceeds the configured limit")
INTERNAL = error("`internal_error`: unexpected server failure")
