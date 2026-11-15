"""FastAPI dependencies and the Protocols the API layer depends on."""

from typing import Annotated, Protocol

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from structlog.contextvars import bind_contextvars

from qumind.core.auth.errors import InvalidApiKey
from qumind.core.auth.schemas import ClientApp

_bearer = HTTPBearer(auto_error=False, description="Client app API key")


class ApiKeyResolver(Protocol):
    """Satisfied by ``core.auth.service.AuthService``."""

    async def resolve_api_key(self, raw_key: str) -> ClientApp: ...


class ReadinessCheck(Protocol):
    """A dependency probe for ``/readyz``. ``check`` raises when the dependency is down."""

    name: str

    async def check(self) -> None: ...


def get_auth(request: Request) -> ApiKeyResolver:
    resolver: ApiKeyResolver = request.app.state.auth
    return resolver


async def require_client_app(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    auth: Annotated[ApiKeyResolver, Depends(get_auth)],
) -> ClientApp:
    """Resolve the Bearer API key to its client app; any miss is the same 401."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise InvalidApiKey
    client_app = await auth.resolve_api_key(credentials.credentials)
    bind_contextvars(client_app_id=str(client_app.id))
    return client_app
