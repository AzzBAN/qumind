"""Fetch a client-supplied HTTPS URL into bytes (D29, D30).

Every hop is validated by ``validate_url`` and the request is built from the URL it returns,
so the only thing dialed is a validated target; the guarded transport then checks the resolved
address at connect time. Redirects are followed by hand and the request is built directly
(no ``httpx.AsyncClient``: no cookies, auth, proxies, or hidden headers). The body is read
raw, never decompressed, and capped.

Failures are domain errors with fixed, client-safe text. Which check refused a target, and the
host and address involved, appear only in server logs, and only the host, never the URL.
"""

import asyncio
import ssl
from dataclasses import dataclass
from typing import Final

import httpcore
import httpx
import structlog

from qumind.core.config import FetchSettings
from qumind.core.documents.errors import EmptyFile, FileTooLarge
from qumind.core.ingestion.errors import FetchBlocked, FetchFailed, FetchReason, FetchTransient
from qumind.core.ingestion.parsers import MediaType, resolve_media_type
from qumind.core.net import (
    AddressPolicy,
    EgressBlocked,
    InvalidEgressUrl,
    guarded_transport,
    validate_url,
)

log = structlog.get_logger(__name__)

STATUS_OK: Final = 200
REDIRECT_STATUSES: Final = frozenset({301, 302, 303, 307, 308})
TRANSIENT_STATUSES: Final = frozenset({408, 429, 500, 502, 503, 504})
IDENTITY: Final = "identity"
# The guarded transport reports every name-resolution problem (failure, no answer, busy pool,
# lookup timeout is a ConnectTimeout) as a ``ConnectError`` whose message starts with this.
DNS_ERROR_PREFIX: Final = "name resolution"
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

type FetchError = FetchFailed | FetchTransient


@dataclass(frozen=True, slots=True)
class FetchedFile:
    data: bytes
    media_type: MediaType


def _has_tls_cause(error: BaseException) -> bool:
    current: BaseException | None = error
    for _ in range(MAX_CAUSE_DEPTH):
        if current is None:
            return False
        if isinstance(current, ssl.SSLError):
            return True
        current = current.__cause__ or current.__context__
    return False


def classify_network_error(error: Exception) -> FetchError:
    """Map a raw ``httpcore`` (or socket) failure to a retryable or permanent fetch error."""
    if _has_tls_cause(error):
        return FetchFailed(FetchReason.TLS_ERROR)
    if isinstance(error, httpcore.ConnectError):
        if str(error).startswith(DNS_ERROR_PREFIX):
            return FetchTransient(FetchReason.DNS_FAILED)
        return FetchTransient(FetchReason.CONNECT_FAILED)
    if isinstance(error, httpcore.TimeoutException):
        return FetchTransient(FetchReason.TIMEOUT)
    if isinstance(error, httpcore.LocalProtocolError | httpcore.UnsupportedProtocol):
        return FetchFailed(FetchReason.PROTOCOL_ERROR)
    if isinstance(error, httpcore.ProxyError):
        return FetchFailed(FetchReason.PROTOCOL_ERROR)
    return FetchTransient(FetchReason.CONNECTION_LOST)


class UrlFetcher:
    """Fetches one URL per ``fetch`` call over a shared guarded transport.

    Build the transport once per worker process with ``core.net.guarded_transport`` and the
    same settings; the fetcher owns it from then on and ``aclose`` closes it.
    """

    def __init__(
        self,
        transport: httpx.AsyncBaseTransport,
        settings: FetchSettings,
        *,
        max_file_bytes: int,
        policy: AddressPolicy | None = None,
    ) -> None:
        self._transport = transport
        self._settings = settings
        self._max_file_bytes = max_file_bytes
        self._policy = policy or AddressPolicy.from_settings(settings)
        self._headers = {
            "User-Agent": settings.user_agent,
            "Accept": "*/*",
            "Accept-Encoding": IDENTITY,
        }
        self._timeouts = {
            "connect": settings.connect_timeout_s,
            "read": settings.read_timeout_s,
            "write": settings.read_timeout_s,
            "pool": settings.connect_timeout_s,
        }

    @classmethod
    def from_settings(cls, settings: FetchSettings, *, max_file_bytes: int) -> "UrlFetcher":
        """The one fetcher of a worker process: transport and address policy from one place.

        Both come from the same ``settings``, so the URL checks and the connect-time checks
        cannot differ. Create it once at wiring time and ``aclose`` it on shutdown.
        """
        policy = AddressPolicy.from_settings(settings)
        transport = guarded_transport(settings, policy=policy)
        return cls(transport, settings, max_file_bytes=max_file_bytes, policy=policy)

    async def aclose(self) -> None:
        await self._transport.aclose()

    async def fetch(self, url: str) -> FetchedFile:
        """Return the file at ``url``, or raise a fetch, size, empty, or media-type error."""
        try:
            async with asyncio.timeout(self._settings.total_timeout_s):
                return await self._follow(url)
        except TimeoutError as e:
            raise FetchTransient(FetchReason.TIMEOUT) from e

    async def _follow(self, raw_url: str) -> FetchedFile:
        current = self._validate(raw_url)
        max_redirects = self._settings.max_redirects
        for hop in range(max_redirects + 1):
            response = await self._send(current, hop)
            try:
                if response.status_code not in REDIRECT_STATUSES:
                    return await self._read(response, current.host)
                if hop == max_redirects:
                    raise FetchFailed(FetchReason.TOO_MANY_REDIRECTS)
                current = self._redirect_target(current, response)
            finally:
                await response.aclose()
        raise FetchFailed(FetchReason.TOO_MANY_REDIRECTS)  # unreachable: the loop returns/raises

    def _validate(self, raw: str) -> httpx.URL:
        try:
            return validate_url(raw, self._policy)
        except InvalidEgressUrl as e:
            log.warning("fetch_url_rejected", reason=e.reason.value)
            raise FetchBlocked from e

    async def _send(self, url: httpx.URL, hop: int) -> httpx.Response:
        request = httpx.Request(
            "GET", url, headers=self._headers, extensions={"timeout": dict(self._timeouts)}
        )
        log.info("fetch_request", host=url.host, hop=hop)
        try:
            return await self._transport.handle_async_request(request)
        except EgressBlocked as e:
            raise FetchBlocked from e
        except _NETWORK_ERRORS as e:
            raise self._network_error(e, url.host) from e

    def _network_error(self, error: Exception, host: str) -> FetchError:
        classified = classify_network_error(error)
        log.warning(
            "fetch_network_error",
            host=host,
            error=type(error).__name__,
            reason=classified.reason.value,
        )
        return classified

    def _redirect_target(self, current: httpx.URL, response: httpx.Response) -> httpx.URL:
        location = response.headers.get("location", "").strip()
        if not location:
            raise FetchFailed(FetchReason.INVALID_REDIRECT)
        try:
            target = current.join(location)
        except httpx.InvalidURL as e:
            raise FetchFailed(FetchReason.INVALID_REDIRECT) from e
        return self._validate(str(target))

    async def _read(self, response: httpx.Response, host: str) -> FetchedFile:
        status = response.status_code
        log.info("fetch_response", host=host, status=status)
        if status != STATUS_OK:
            if status in TRANSIENT_STATUSES:
                raise FetchTransient(FetchReason.HTTP_STATUS, http_status=status)
            raise FetchFailed(FetchReason.HTTP_STATUS, http_status=status)
        self._check_encoding(response)
        self._check_length(response)
        media_type = resolve_media_type(response.headers.get("content-type", ""))
        data = await self._read_body(response, host)
        if not data:
            raise EmptyFile
        return FetchedFile(data=data, media_type=media_type)

    @staticmethod
    def _check_encoding(response: httpx.Response) -> None:
        for value in response.headers.get_list("content-encoding"):
            for coding in value.split(","):
                if coding.strip().lower() not in {"", IDENTITY}:
                    raise FetchFailed(FetchReason.CONTENT_ENCODING)

    def _check_length(self, response: httpx.Response) -> None:
        try:
            declared = int(response.headers.get("content-length", ""))
        except ValueError:
            return  # absent or malformed: the streaming cap still applies
        if declared > self._max_file_bytes:
            raise FileTooLarge

    async def _read_body(self, response: httpx.Response, host: str) -> bytes:
        buffer = bytearray()
        try:
            async for chunk in response.aiter_raw():
                if len(buffer) + len(chunk) > self._max_file_bytes:
                    raise FileTooLarge
                buffer.extend(chunk)
        except _NETWORK_ERRORS as e:
            raise self._network_error(e, host) from e
        return bytes(buffer)


class ConcurrencyLimitedFetcher:
    """Caps the downloads one process runs at once (``QUMIND_FETCH__MAX_CONCURRENCY``).

    Wraps the process's ``UrlFetcher``; callers beyond the cap wait for a slot.
    """

    def __init__(self, inner: UrlFetcher, *, max_concurrency: int) -> None:
        if max_concurrency < 1:
            msg = f"max_concurrency must be positive, got {max_concurrency}"
            raise ValueError(msg)
        self._inner = inner
        self._slots = asyncio.Semaphore(max_concurrency)

    async def fetch(self, url: str) -> FetchedFile:
        async with self._slots:
            return await self._inner.fetch(url)

    async def aclose(self) -> None:
        await self._inner.aclose()
