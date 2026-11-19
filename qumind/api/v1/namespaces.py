"""``/v1/namespaces``: idempotent upsert, freeze, unfreeze, and delete (asynchronous purge)."""

from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Response, status
from pydantic import BaseModel, ConfigDict, Field

from qumind.api.deps import NamespaceOperations, get_namespaces, require_client_app
from qumind.api.errors import ErrorEnvelope
from qumind.api.v1.keys import ExternalKey
from qumind.api.v1.responses import invalid
from qumind.core.auth.schemas import ClientApp
from qumind.core.tenancy.schemas import NamespaceRead

router = APIRouter(prefix="/namespaces", tags=["namespaces"])


class NamespaceResponse(BaseModel):
    """A namespace as the client sees it. Internal ids and the purge state are never exposed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    namespace: str = Field(description="The client-supplied namespace key", examples=["org-42"])
    status: Literal["active", "frozen"] = Field(
        description="`frozen` namespaces keep their data and accept ingestion but reject new jobs",
        examples=["active"],
    )
    frozen_at: datetime | None = Field(
        description="When it was frozen (UTC); null unless frozen",
        examples=["2026-11-15T10:00:00Z"],
    )
    created_at: datetime = Field(
        description="Creation time (UTC)", examples=["2026-11-15T09:00:00Z"]
    )


def _respond(namespace: NamespaceRead) -> NamespaceResponse:
    return NamespaceResponse.model_validate(
        {
            "namespace": namespace.external_key,
            "status": namespace.status.value,
            "frozen_at": namespace.frozen_at,
            "created_at": namespace.created_at,
        }
    )


def _error(description: str) -> dict[str, object]:
    return {"model": ErrorEnvelope, "description": description}


_UNAUTHORIZED = _error("`invalid_api_key`: the Bearer API key is missing, malformed, or revoked")
_NOT_FOUND = _error(
    "`namespace_not_found`: no such namespace for this client app (including namespaces of "
    "other client apps and namespaces being deleted)"
)
_TOO_LARGE = _error("`payload_too_large`: the request body exceeds the configured limit")
_INVALID = invalid(
    "`validation_error`: the namespace key is empty, too long, or has disallowed characters"
)
_INTERNAL = _error("`internal_error`: unexpected server failure")

_AUTH_NOTE = "Requires `Authorization: Bearer <api key>`."
_ISOLATION_NOTE = (
    "A namespace belonging to another client app is indistinguishable from a missing one "
    "(`404`, never `403`)."
)


@router.put(
    "/{namespace}",
    summary="Ensure a namespace exists",
    description=(
        "Creates the namespace if it does not exist and otherwise returns it unchanged. "
        "Safe to repeat: it never changes the status of an existing namespace, so a "
        "frozen namespace stays frozen.\n\n"
        f"**Auth.** {_AUTH_NOTE}\n\n"
        "**Namespace rules.** Keys are scoped to your client app; the same key under another "
        "client app is a different namespace. The call takes no request body.\n\n"
        "**Side effects.** Inserts one namespace row on first call; none afterwards.\n\n"
        "**Errors.** `409 namespace_purging` while a previous namespace under this key is "
        "still being deleted; retry after the deletion finishes."
    ),
    response_model=NamespaceResponse,
    responses={
        401: _UNAUTHORIZED,
        409: _error("`namespace_purging`: the namespace is being deleted; retry later"),
        413: _TOO_LARGE,
        422: _INVALID,
        500: _INTERNAL,
    },
)
async def put_namespace(
    namespace: ExternalKey,
    client_app: Annotated[ClientApp, Depends(require_client_app)],
    operations: Annotated[NamespaceOperations, Depends(get_namespaces)],
) -> NamespaceResponse:
    return _respond(await operations.put(client_app.id, namespace))


@router.post(
    "/{namespace}/freeze",
    summary="Freeze a namespace",
    description=(
        "Marks the namespace `frozen`: its data is kept and ingestion still works, but new "
        "jobs are rejected with `409 namespace_frozen`. Freezing a frozen namespace is a "
        "no-op that returns the current state.\n\n"
        f"**Auth.** {_AUTH_NOTE}\n\n"
        f"**Namespace rules.** {_ISOLATION_NOTE} A namespace being deleted is also `404`.\n\n"
        "**Side effects.** Sets `status` to `frozen` and records `frozen_at` the first time.\n\n"
        "**Errors.** `404 namespace_not_found`."
    ),
    response_model=NamespaceResponse,
    responses={
        401: _UNAUTHORIZED,
        404: _NOT_FOUND,
        413: _TOO_LARGE,
        422: _INVALID,
        500: _INTERNAL,
    },
)
async def freeze_namespace(
    namespace: ExternalKey,
    client_app: Annotated[ClientApp, Depends(require_client_app)],
    operations: Annotated[NamespaceOperations, Depends(get_namespaces)],
) -> NamespaceResponse:
    return _respond(await operations.freeze(client_app.id, namespace))


@router.post(
    "/{namespace}/unfreeze",
    summary="Unfreeze a namespace",
    description=(
        "Returns a frozen namespace to `active` so it accepts new jobs again. Unfreezing an "
        "active namespace is a no-op that returns the current state.\n\n"
        f"**Auth.** {_AUTH_NOTE}\n\n"
        f"**Namespace rules.** {_ISOLATION_NOTE} A namespace being deleted is also `404`.\n\n"
        "**Side effects.** Sets `status` to `active` and clears `frozen_at`.\n\n"
        "**Errors.** `404 namespace_not_found`."
    ),
    response_model=NamespaceResponse,
    responses={
        401: _UNAUTHORIZED,
        404: _NOT_FOUND,
        413: _TOO_LARGE,
        422: _INVALID,
        500: _INTERNAL,
    },
)
async def unfreeze_namespace(
    namespace: ExternalKey,
    client_app: Annotated[ClientApp, Depends(require_client_app)],
    operations: Annotated[NamespaceOperations, Depends(get_namespaces)],
) -> NamespaceResponse:
    return _respond(await operations.unfreeze(client_app.id, namespace))


@router.delete(
    "/{namespace}",
    summary="Delete a namespace",
    description=(
        "Starts the permanent deletion of the namespace: every collection, document, file, "
        "chunk, topic, job, webhook delivery and usage record it owns is removed, and so are "
        "its stored files. The deletion runs asynchronously and cannot be undone. The "
        "response carries no body and no status to poll: the namespace is treated as gone "
        "from this call on.\n\n"
        f"**Auth.** {_AUTH_NOTE}\n\n"
        f"**Namespace rules.** {_ISOLATION_NOTE} Frozen namespaces can be deleted. Once the "
        "call returns, the namespace is `404` to every route, and new work for it is "
        "rejected; `PUT` on the same key answers `409 namespace_purging` until the deletion "
        "has finished, after which the key can be created again.\n\n"
        "**Side effects.** Queued jobs are cancelled and running jobs stop at their next "
        "step; no webhook is sent for them, and pending webhook deliveries are dropped.\n\n"
        "**Errors.** `404 namespace_not_found`, which a repeated delete also gets."
    ),
    status_code=status.HTTP_202_ACCEPTED,
    response_class=Response,
    responses={
        401: _UNAUTHORIZED,
        404: _NOT_FOUND,
        413: _TOO_LARGE,
        422: _INVALID,
        500: _INTERNAL,
    },
)
async def delete_namespace(
    namespace: ExternalKey,
    client_app: Annotated[ClientApp, Depends(require_client_app)],
    operations: Annotated[NamespaceOperations, Depends(get_namespaces)],
) -> Response:
    await operations.purge(client_app.id, namespace)
    return Response(status_code=status.HTTP_202_ACCEPTED)
