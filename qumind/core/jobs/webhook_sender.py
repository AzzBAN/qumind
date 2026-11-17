"""Outbound webhook POST through the egress guard (D30, R11).

``GuardedWebhookSender`` owns a transport built from ``WebhookSettings`` only: its own
``AddressPolicy`` (HTTPS, public addresses, ``webhook.allowed_ports``), never the fetch policy.
The URL is validated and the host resolved and checked at send time, on every attempt. Redirects
are never followed (a 3xx is returned as a status and counts as a failed attempt). No cookies,
no auth, no proxies; only the headers built here are sent. Logs carry the host and a reason
code, never the URL.
"""

import asyncio
import ssl
from collections.abc import Mapping
from enum import StrEnum
from typing import Final, Protocol

import httpcore
import httpx

from qumind.core.config import WebhookSettings
from qumind.core.errors import QumindError
from qumind.core.net import (
    AddressPolicy,
    EgressBlocked,
    InvalidEgressUrl,
    guarded_transport,
    validate_url,
)
from qumind.core.observability import get_logger

__all__ = ["GuardedWebhookSender", "SendFailure", "WebhookSendFailed", "WebhookSender"]

_log = get_logger(__name__)

MAX_CAUSE_DEPTH: Final = 5
_NETWORK_ERRORS: Final = (
    httpcore.TimeoutException,
    httpcore.NetworkError,
    httpcore.ProtocolError,
    httpcore.UnsupportedProtocol,
    httpcore.ConnectionNotAvailable,
    httpcore.ProxyError,
    OSError,
)


class SendFailure(StrEnum):
    """Why no response was obtained. Server-side only (logs); never client-visible."""

    URL_REJECTED = "url_rejected"
    BLOCKED = "blocked"
    TIMEOUT = "timeout"
    CONNECT_FAILED = "connect_failed"
    TLS_ERROR = "tls_error"
    CONNECTION_LOST = "connection_lost"


class WebhookSendFailed(QumindError):  # noqa: N818  # reads as the event
    code = "webhook_send_failed"
    default_message = "The webhook could not be delivered"

    def __init__(self, reason: SendFailure) -> None:
        self.reason = reason
        super().__init__()


class WebhookSender(Protocol):
    async def post(self, url: str, *, body: bytes, headers: Mapping[str, str]) -> int:
        """POST ``body`` and return the HTTP status; raise ``WebhookSendFailed`` otherwise."""
        ...


def _has_tls_cause(error: BaseException) -> bool:
    current: BaseException | None = error
    for _ in range(MAX_CAUSE_DEPTH):
        if current is None:
            return False
        if isinstance(current, ssl.SSLError):
            return True
        current = current.__cause__ or current.__context__
    return False


def _classify(error: Exception) -> SendFailure:
    if _has_tls_cause(error):
        return SendFailure.TLS_ERROR
    if isinstance(error, httpcore.TimeoutException | TimeoutError):
        return SendFailure.TIMEOUT
    if isinstance(error, httpcore.ConnectError):
        return SendFailure.CONNECT_FAILED
    return SendFailure.CONNECTION_LOST


class GuardedWebhookSender:
    """One per worker process; ``aclose`` closes its transport."""

    def __init__(self, transport: httpx.AsyncBaseTransport, settings: WebhookSettings) -> None:
        self._transport = transport
        self._settings = settings
        self._policy = AddressPolicy.from_settings(settings.egress_settings())

    @classmethod
    def from_settings(cls, settings: WebhookSettings) -> "GuardedWebhookSender":
        return cls(guarded_transport(settings.egress_settings()), settings)

    async def aclose(self) -> None:
        await self._transport.aclose()

    async def post(self, url: str, *, body: bytes, headers: Mapping[str, str]) -> int:
        try:
            target = validate_url(url, self._policy)
        except InvalidEgressUrl as error:
            _log.warning("webhook_url_rejected", reason=error.reason.value)
            raise WebhookSendFailed(SendFailure.URL_REJECTED) from error
        request = httpx.Request(
            "POST",
            target,
            content=body,
            headers={
                "User-Agent": self._settings.user_agent,
                "Accept": "*/*",
                "Accept-Encoding": "identity",
                "Content-Type": "application/json",
                **headers,
            },
            extensions={
                "timeout": {
                    "connect": self._settings.connect_timeout_s,
                    "read": self._settings.read_timeout_s,
                    "write": self._settings.read_timeout_s,
                    "pool": self._settings.connect_timeout_s,
                }
            },
        )
        try:
            return await self._send(request)
        except EgressBlocked as error:  # the guard already logged host and reason
            raise WebhookSendFailed(SendFailure.BLOCKED) from error
        except (*_NETWORK_ERRORS, TimeoutError) as error:
            reason = _classify(error)
            _log.warning("webhook_send_failed", host=target.host, reason=reason.value)
            raise WebhookSendFailed(reason) from error

    async def _send(self, request: httpx.Request) -> int:
        async with asyncio.timeout(self._settings.total_timeout_s):
            response = await self._transport.handle_async_request(request)
            try:
                return response.status_code
            finally:
                await response.aclose()
