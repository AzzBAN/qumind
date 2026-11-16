"""Error-response documentation shared by the ``/v1`` routers."""

from qumind.api.errors import ErrorEnvelope

AUTH_NOTE = "Requires `Authorization: Bearer <api key>`."
ISOLATION_NOTE = (
    "A namespace belonging to another client app is indistinguishable from a missing one "
    "(`404`, never `403`)."
)


def error(description: str) -> dict[str, object]:
    return {"model": ErrorEnvelope, "description": description}


BAD_REQUEST = error("`malformed_request`: the request body is not parseable JSON")
UNAUTHORIZED = error("`invalid_api_key`: the Bearer API key is missing, malformed, or revoked")
TOO_LARGE = error("`payload_too_large`: the request body exceeds the configured limit")
INTERNAL = error("`internal_error`: unexpected server failure")
