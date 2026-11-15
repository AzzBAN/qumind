"""One HTTP attempt against an OpenAI-compatible server, classified for retry and metering.

``ModelTransport`` wraps the process-wide ``httpx.AsyncClient`` (owned by the caller, e.g.
the API lifespan or worker startup) and applies the role's timeout per request. Every
failure surfaces as ``AttemptError`` with an ``AttemptOutcome``; the gateway decides what
to retry and which domain error to raise. Server error bodies and invalid response bodies
are never attached to exceptions or logs: they can echo prompts or source text.

Every request is sent with ``follow_redirects=False`` whatever the injected client's default,
so a 3xx can never resend the payload (source text, the role's API key) to another host. A
role's ``api_key`` is added per request as ``Authorization: Bearer``, never as a client
default header, and never stored on ``AttemptError``.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

import httpx
from pydantic import BaseModel, ValidationError

from qumind.core.config import ModelRole, ModelRoleSettings
from qumind.core.llm.usage import TRANSIENT_OUTCOMES
from qumind.core.usage_types import AttemptOutcome

MIN_POOL_CONNECTIONS: Final = 8
DEFAULT_CLIENT_TIMEOUT_S: Final = 30.0
HTTP_REQUEST_TIMEOUT: Final = 408
HTTP_TOO_MANY_REQUESTS: Final = 429
HTTP_SERVER_ERROR: Final = 500
HTTP_SUCCESS_RANGE: Final = range(200, 300)


class AttemptError(Exception):
    """A failed attempt. Internal to the gateway; never shown to clients."""

    def __init__(
        self,
        outcome: AttemptOutcome,
        *,
        status_code: int | None = None,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(f"model attempt failed: {outcome.value}")
        self.outcome = outcome
        self.status_code = status_code
        self.retry_after_s = retry_after_s

    @property
    def is_transient(self) -> bool:
        return self.outcome in TRANSIENT_OUTCOMES


@dataclass(frozen=True, slots=True)
class TransportReply[W: BaseModel]:
    body: W
    status_code: int


def pool_limits(models: Mapping[ModelRole, ModelRoleSettings]) -> httpx.Limits:
    """Connection pool sized to the sum of the roles' ``max_concurrency`` (per process).

    The gateway's semaphores cap in-flight requests per role in this process, so this many
    connections means a slot never waits on the pool; keep-alive matches it so steady load
    does not churn connections. ``MIN_POOL_CONNECTIONS`` is the floor.
    """
    size = max(MIN_POOL_CONNECTIONS, sum(s.max_concurrency for s in models.values()))
    return httpx.Limits(max_connections=size, max_keepalive_connections=size)


def build_http_client(models: Mapping[ModelRole, ModelRoleSettings]) -> httpx.AsyncClient:
    """The shared, per-process client for model servers (see ``pool_limits``).

    Per-request timeouts come from role config; redirects are never followed.
    """
    return httpx.AsyncClient(
        timeout=DEFAULT_CLIENT_TIMEOUT_S,
        limits=pool_limits(models),
        follow_redirects=False,
    )


def endpoint_url(settings: ModelRoleSettings, path: str) -> str:
    return f"{settings.base_url.rstrip('/')}/{path.lstrip('/')}"


class ModelTransport:
    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client

    async def post[W: BaseModel](
        self,
        settings: ModelRoleSettings,
        path: str,
        payload: dict[str, object],
        response_model: type[W],
    ) -> TransportReply[W]:
        try:
            response = await self._client.post(
                endpoint_url(settings, path),
                json=payload,
                headers=_auth_headers(settings),
                timeout=httpx.Timeout(settings.timeout_s),
                follow_redirects=False,
            )
        except httpx.TimeoutException as exc:
            raise AttemptError(AttemptOutcome.TIMEOUT) from exc
        except httpx.RequestError as exc:
            raise AttemptError(AttemptOutcome.TRANSPORT_ERROR) from exc
        _raise_for_status(response)
        try:
            body = response_model.model_validate_json(response.content)
        except ValidationError:
            # ``from None``: the validation error quotes the body, which may echo sources.
            raise AttemptError(
                AttemptOutcome.MALFORMED_RESPONSE, status_code=response.status_code
            ) from None
        return TransportReply(body=body, status_code=response.status_code)


def _auth_headers(settings: ModelRoleSettings) -> dict[str, str] | None:
    if settings.api_key is None:
        return None
    return {"Authorization": f"Bearer {settings.api_key.get_secret_value()}"}


def _raise_for_status(response: httpx.Response) -> None:
    status = response.status_code
    if status in HTTP_SUCCESS_RANGE:
        return
    if status == HTTP_TOO_MANY_REQUESTS:
        raise AttemptError(
            AttemptOutcome.RATE_LIMITED,
            status_code=status,
            retry_after_s=_retry_after_s(response),
        )
    if status >= HTTP_SERVER_ERROR:
        raise AttemptError(AttemptOutcome.SERVER_ERROR, status_code=status)
    if status == HTTP_REQUEST_TIMEOUT:
        raise AttemptError(AttemptOutcome.TIMEOUT, status_code=status)
    raise AttemptError(AttemptOutcome.REJECTED, status_code=status)


def _retry_after_s(response: httpx.Response) -> float | None:
    """``Retry-After`` in seconds; the HTTP-date form is ignored (backoff applies)."""
    value = response.headers.get("retry-after")
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None
