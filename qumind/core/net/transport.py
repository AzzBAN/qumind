"""Guarded transport for server-side HTTP (D30).

``GuardedNetworkBackend`` resolves the host inside the connect step, refuses the request if
any answer is not a permitted public address, and dials the validated IP literal. The
``httpcore`` connection still starts TLS with the origin host name, so certificate and SNI
checks apply to the name the client supplied, not to the pinned address.

``guarded_transport`` returns an ``httpx.AsyncBaseTransport`` over one ``httpcore`` pool. It
is meant to be driven with ``httpx.Request`` objects directly (no ``AsyncClient``: no cookie
jar, no auth, no ``trust_env`` proxies, no automatic redirects). It raises ``httpcore``
exceptions for network failures; ``EgressBlocked`` for refused targets.

Nothing in this module logs a URL; refusals log the host and a reason code only.
"""

import asyncio
import ipaddress
import socket
import ssl
import threading
from collections.abc import AsyncIterable, AsyncIterator, Callable, Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Protocol, cast

import httpcore
import httpx
import structlog

from qumind.core.config import FetchSettings
from qumind.core.net.errors import BlockReason, EgressBlocked
from qumind.core.net.policy import AddressPolicy, IPAddress

log = structlog.get_logger(__name__)

HTTPS = "https"
_SOCKADDR_ADDRESS_INDEX = 0
DNS_THREAD_PREFIX = "qumind-dns"


class Resolver(Protocol):
    """Resolves a host name to IP address strings (A and AAAA)."""

    async def resolve(self, host: str, port: int) -> Sequence[str]: ...


type GetAddrInfo = Callable[..., list[tuple[Any, ...]]]


class GetAddrInfoResolver:
    """System resolver on its own small thread pool; failures become ``ConnectError``.

    ``asyncio.timeout`` cancels the awaiting call but cannot stop a thread inside
    ``getaddrinfo``, so a slot is taken before a lookup is submitted and given back only when
    the thread finishes (the future's done-callback). At most ``max_threads`` lookups can be
    running or stuck; a further one fails fast. The default executor is never used, so stuck
    lookups cannot starve ``asyncio.to_thread`` work.
    """

    def __init__(self, *, max_threads: int, getaddrinfo: GetAddrInfo = socket.getaddrinfo) -> None:
        self._slots = threading.BoundedSemaphore(max_threads)
        self._max_threads = max_threads
        self._in_flight = 0
        self._lock = threading.Lock()
        self._getaddrinfo = getaddrinfo
        self._executor = ThreadPoolExecutor(
            max_workers=max_threads, thread_name_prefix=DNS_THREAD_PREFIX
        )

    @property
    def in_flight(self) -> int:
        """Lookups holding a slot: running threads plus queued submissions."""
        with self._lock:
            return self._in_flight

    def _release(self, _future: object) -> None:
        with self._lock:
            self._in_flight -= 1
        self._slots.release()

    def _submit(self, host: str, port: int) -> Future[list[tuple[Any, ...]]]:
        if not self._slots.acquire(blocking=False):
            log.warning("dns_capacity_exhausted", host=host)
            raise httpcore.ConnectError("name resolution is busy")
        with self._lock:
            self._in_flight += 1
        try:
            future = self._executor.submit(self._getaddrinfo, host, port, type=socket.SOCK_STREAM)
        except RuntimeError as e:  # executor shut down
            self._release(None)
            raise httpcore.ConnectError("name resolution is unavailable") from e
        future.add_done_callback(self._release)
        return future

    async def resolve(self, host: str, port: int) -> Sequence[str]:
        future = self._submit(host, port)
        try:
            infos = await asyncio.wrap_future(future)
        except (socket.gaierror, UnicodeError, OSError) as e:  # gaierror is an OSError too
            raise httpcore.ConnectError("name resolution failed") from e
        addresses = (str(info[4][_SOCKADDR_ADDRESS_INDEX]).partition("%")[0] for info in infos)
        return list(dict.fromkeys(addresses))

    def close(self) -> None:
        """Stop accepting lookups; running ones finish on their own (never waited for)."""
        self._executor.shutdown(wait=False, cancel_futures=True)


def _literal(host: str) -> IPAddress | None:
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return None


class GuardedNetworkBackend(httpcore.AsyncNetworkBackend):
    """Resolve, validate every answer, then dial the validated IP literal."""

    def __init__(
        self,
        *,
        resolver: Resolver,
        policy: AddressPolicy,
        inner: httpcore.AsyncNetworkBackend | None = None,
        default_timeout_s: float | None = None,
    ) -> None:
        self._default_timeout_s = default_timeout_s
        self._resolver = resolver
        self._policy = policy
        self._inner = inner or httpcore.AnyIOBackend()

    def _block(self, host: str, reason: BlockReason) -> EgressBlocked:
        log.warning("egress_blocked", host=host, reason=reason.value)
        return EgressBlocked(reason)

    async def _resolve(self, host: str, port: int, deadline_s: float | None) -> list[str]:
        literal = _literal(host)
        if literal is not None:
            return [str(literal)]
        try:
            async with asyncio.timeout(deadline_s):
                answers = await self._resolver.resolve(host, port)
        except TimeoutError as e:
            raise httpcore.ConnectTimeout("name resolution timed out") from e
        return list(answers)

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,  # noqa: ASYNC109  # httpcore backend signature
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        if not self._policy.is_port_allowed(port):
            raise self._block(host, BlockReason.PORT)
        if not self._policy.is_host_allowed(host):
            raise self._block(host, BlockReason.HOST_NOT_ALLOWED)
        if timeout is None:
            timeout = self._default_timeout_s
        addresses = await self._resolve(host, port, timeout)
        # Any non-public answer refuses the whole request, so a mixed answer cannot be used to
        # reach the private half; an unparseable answer counts as non-public.
        if any(not self._policy.is_allowed(a) for a in addresses):
            raise self._block(host, BlockReason.ADDRESS)
        if not addresses:
            raise httpcore.ConnectError("name resolution returned no addresses")
        return await self._dial(host, port, addresses, timeout, local_address, socket_options)

    async def _dial(
        self,
        host: str,
        port: int,
        addresses: Sequence[str],
        timeout: float | None,  # noqa: ASYNC109  # forwarded to the httpcore backend
        local_address: str | None,
        socket_options: Iterable[Any] | None,
    ) -> httpcore.AsyncNetworkStream:
        last_error: Exception | None = None
        for address in addresses:
            try:
                stream = await self._inner.connect_tcp(
                    address, port, timeout, local_address, socket_options
                )
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as e:
                last_error = e
                continue
            await self._check_peer(host, stream)
            return stream
        raise last_error or httpcore.ConnectError("no address could be reached")

    async def _check_peer(self, host: str, stream: httpcore.AsyncNetworkStream) -> None:
        """Fail closed if the connected peer is missing or not a permitted address."""
        peer = stream.get_extra_info("server_addr")
        if not peer:
            await stream.aclose()
            raise httpcore.ConnectError("peer address unavailable")
        if not self._policy.is_allowed(str(peer[_SOCKADDR_ADDRESS_INDEX])):
            await stream.aclose()
            raise self._block(host, BlockReason.PEER_ADDRESS)

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,  # noqa: ASYNC109  # httpcore backend signature
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        msg = "unix sockets are not available through the egress guard"
        raise httpcore.UnsupportedProtocol(msg)

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


class _ClosableStream(AsyncIterable[bytes], Protocol):
    async def aclose(self) -> None: ...


class _PoolResponseStream(httpx.AsyncByteStream):
    def __init__(self, stream: AsyncIterable[bytes]) -> None:
        self._stream = cast("_ClosableStream", stream)  # httpcore response streams are closable

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for part in self._stream:
            yield part

    async def aclose(self) -> None:
        await self._stream.aclose()


class GuardedTransport(httpx.AsyncBaseTransport):
    """Sends ``httpx.Request`` objects through one pool whose backend is the guard."""

    def __init__(
        self,
        pool: httpcore.AsyncConnectionPool,
        policy: AddressPolicy,
        timeouts: dict[str, float],
        owned_resolver: GetAddrInfoResolver | None = None,
    ) -> None:
        self._resolver = owned_resolver
        self._pool = pool
        self._policy = policy
        self._timeouts = timeouts

    def _effective_timeouts(self, request: httpx.Request) -> dict[str, float]:
        """Fill every missing or ``None`` key from the settings: no wait is ever unbounded."""
        given = request.extensions.get("timeout", {})
        return {key: given.get(key) or default for key, default in self._timeouts.items()}

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.scheme != HTTPS:
            log.warning("egress_blocked", host=request.url.host, reason=BlockReason.SCHEME.value)
            raise EgressBlocked(BlockReason.SCHEME)
        # Only the timeout extension is forwarded: no sni_hostname override, no proxy hints.
        core_request = httpcore.Request(
            method=request.method,
            url=httpcore.URL(
                scheme=request.url.raw_scheme,
                host=request.url.raw_host,
                port=request.url.port,
                target=request.url.raw_path,
            ),
            headers=request.headers.raw,
            content=request.stream,
            extensions={"timeout": self._effective_timeouts(request)},
        )
        response = await self._pool.handle_async_request(core_request)
        if not isinstance(response.stream, AsyncIterable):  # the async pool always streams async
            msg = "unexpected synchronous response stream"
            raise httpcore.ProtocolError(msg)
        return httpx.Response(
            status_code=response.status,
            headers=response.headers,
            stream=_PoolResponseStream(response.stream),
        )

    async def aclose(self) -> None:
        await self._pool.aclose()
        if self._resolver is not None:  # only a resolver this transport created is closed
            self._resolver.close()


def guarded_transport(
    settings: FetchSettings,
    *,
    resolver: Resolver | None = None,
    policy: AddressPolicy | None = None,
    inner_backend: httpcore.AsyncNetworkBackend | None = None,
) -> GuardedTransport:
    """Build the one transport server-side fetches use (``retries=0``, HTTP/1.1, verified TLS).

    Connections are not kept alive, so every request is resolved and validated afresh.

    This is NOT a URL validator: it checks the address and port at connect time only. Callers
    must dial only the ``httpx.URL`` returned by ``validate_url`` (scheme, userinfo, host
    syntax, and redirects are validated there). Missing timeouts come from ``settings``.
    """
    policy = policy or AddressPolicy.from_settings(settings)
    owned = (
        None if resolver is not None else GetAddrInfoResolver(max_threads=settings.dns_max_threads)
    )
    active: Resolver = resolver if resolver is not None else cast("GetAddrInfoResolver", owned)
    backend = GuardedNetworkBackend(
        resolver=active,
        policy=policy,
        inner=inner_backend,
        default_timeout_s=settings.connect_timeout_s,
    )
    ssl_context: ssl.SSLContext = httpx.create_ssl_context(verify=True, trust_env=False)
    pool = httpcore.AsyncConnectionPool(
        ssl_context=ssl_context,
        max_connections=settings.max_concurrency,
        max_keepalive_connections=0,
        http1=True,
        http2=False,
        retries=0,
        network_backend=backend,
    )
    timeouts = {
        "connect": settings.connect_timeout_s,
        "read": settings.read_timeout_s,
        "write": settings.read_timeout_s,
        "pool": settings.connect_timeout_s,
    }
    return GuardedTransport(pool, policy, timeouts, owned_resolver=owned)
