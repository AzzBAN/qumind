import asyncio
import socket
import ssl
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

import httpcore
import httpx
import pytest
import structlog.testing

from qumind.core.config import FetchSettings
from qumind.core.documents.errors import EmptyFile, FileTooLarge
from qumind.core.ingestion.errors import (
    FetchBlocked,
    FetchFailed,
    FetchReason,
    FetchTransient,
    UnsupportedMediaType,
)
from qumind.core.ingestion.fetcher import UrlFetcher
from qumind.core.ingestion.parsers import MediaType
from qumind.core.net import GetAddrInfoResolver, guarded_transport
from tests.fakes.network import FakeResolver, ScriptedNetworkBackend

HOST = "files.example.com"
URL = f"https://{HOST}/docs/a.md?token=secret"
OTHER = "https://cdn.example.org/b.md"
MAX_BYTES = 100
TEXT = {"Content-Type": "text/plain"}


class _Body(httpx.AsyncByteStream):
    def __init__(self, chunks: Sequence[bytes], *, then: BaseException | None = None) -> None:
        self._chunks = list(chunks)
        self._then = then
        self.closed = False
        self.reads = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            self.reads += 1
            yield chunk
        if self._then is not None:
            raise self._then

    async def aclose(self) -> None:
        self.closed = True


class _Hang(_Body):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b"x"
        await asyncio.Event().wait()  # never set: only the deadline ends this


type Route = Callable[[httpx.Request], httpx.Response] | httpx.Response | BaseException


class _Routes(httpx.AsyncBaseTransport):
    """Answers by URL (without fragment); records every request that reaches the wire."""

    def __init__(self, routes: dict[str, Route | list[Route]]) -> None:
        self._routes = {k: (list(v) if isinstance(v, list) else [v]) for k, v in routes.items()}
        self.requests: list[httpx.Request] = []
        self.streams: list[_Body] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        queue = self._routes[str(request.url)]
        route = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(route, BaseException):
            raise route
        return route(request) if callable(route) else route


def _resp(
    status: int = 200,
    body: bytes | _Body = b"hello",
    headers: dict[str, str] | None = None,
    *,
    transport: list[_Body] | None = None,
) -> httpx.Response:
    stream = body if isinstance(body, _Body) else _Body([body])
    if transport is not None:
        transport.append(stream)
    return httpx.Response(status, headers=headers if headers is not None else TEXT, stream=stream)


def _redirect(location: str | None, status: int = 302) -> httpx.Response:
    headers = {} if location is None else {"Location": location}
    return httpx.Response(status, headers=headers, stream=_Body([]))


def _fetcher(
    transport: httpx.AsyncBaseTransport,
    *,
    settings: FetchSettings | None = None,
    max_bytes: int = MAX_BYTES,
) -> UrlFetcher:
    return UrlFetcher(transport, settings or FetchSettings(), max_file_bytes=max_bytes)


async def _run(routes: dict[str, Route | list[Route]], url: str = URL, **kw: Any) -> Any:
    return await _fetcher(_Routes(routes), **kw).fetch(url)


def _clean(url: str) -> str:
    return str(httpx.URL(url))


async def test_successful_fetch_returns_bytes_and_media_type() -> None:
    result = await _run(
        {_clean(URL): _resp(headers={"Content-Type": "Text/Markdown; charset=utf-8"})}
    )

    assert (result.data, result.media_type) == (b"hello", MediaType.MARKDOWN)


@pytest.mark.parametrize(
    "url",
    [
        "http://files.example.com/a",
        "https://localhost/a",
        "https://127.0.0.1/a",
        "https://10.0.0.1/a",
    ],
)
async def test_unacceptable_urls_rejected_without_a_request(url: str) -> None:
    transport = _Routes({})

    with pytest.raises(FetchBlocked):
        await _fetcher(transport).fetch(url)

    assert transport.requests == []


async def test_http_url_rejected() -> None:
    with pytest.raises(FetchBlocked):
        await _run({}, "http://files.example.com/a")


async def test_private_ip_rejected() -> None:
    with pytest.raises(FetchBlocked):
        await _run({}, "https://169.254.169.254/latest/meta-data")


@pytest.mark.parametrize(
    "location",
    [
        "https://10.0.0.5/x",
        "https://[::1]/x",
        "https://localhost/x",
        "http://cdn.example.org/x",
        "https://cdn.example.org:8443/x",
        "https://user:pw@cdn.example.org/x",
    ],
)
async def test_redirect_to_unacceptable_target_rejected(location: str) -> None:
    transport = _Routes({_clean(URL): _redirect(location)})

    with pytest.raises(FetchBlocked):
        await _fetcher(transport).fetch(URL)

    assert len(transport.requests) == 1


async def test_redirect_to_private_rejected() -> None:
    with pytest.raises(FetchBlocked):
        await _run({_clean(URL): _redirect("https://192.168.0.1/x")})


async def test_redirect_to_http_rejected() -> None:
    with pytest.raises(FetchBlocked):
        await _run({_clean(URL): _redirect("http://cdn.example.org/x")})


async def test_redirect_to_disallowed_port_rejected() -> None:
    with pytest.raises(FetchBlocked):
        await _run({_clean(URL): _redirect("https://cdn.example.org:8443/x")})


async def test_redirect_chain_over_limit_fails_too_many_redirects() -> None:
    hops = {
        _clean(f"https://h{i}.example.com/"): _redirect(f"https://h{i + 1}.example.com/")
        for i in range(10)
    }
    transport = _Routes(hops)

    with pytest.raises(FetchFailed) as caught:
        await _fetcher(transport, settings=FetchSettings(max_redirects=3)).fetch(
            "https://h0.example.com/"
        )

    assert caught.value.reason is FetchReason.TOO_MANY_REDIRECTS
    assert len(transport.requests) == 4


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
async def test_cross_host_redirect_to_public_host_followed(status: int) -> None:
    result = await _run({_clean(URL): _redirect(OTHER, status), OTHER: _resp()})

    assert result.data == b"hello"


async def test_relative_location_resolved_against_current_url() -> None:
    transport = _Routes(
        {
            "https://files.example.com/docs/a.md": _redirect("../other/b.md#frag"),
            "https://files.example.com/other/b.md": _redirect("/root.md"),
            "https://files.example.com/root.md": _resp(),
        }
    )

    await _fetcher(transport).fetch("https://files.example.com/docs/a.md")

    assert [str(r.url) for r in transport.requests] == [
        "https://files.example.com/docs/a.md",
        "https://files.example.com/other/b.md",
        "https://files.example.com/root.md",
    ]


@pytest.mark.parametrize("location", [None, "", "   "])
async def test_redirect_without_location_fails(location: str | None) -> None:
    with pytest.raises(FetchFailed) as caught:
        await _run({_clean(URL): _redirect(location)})

    assert caught.value.reason is FetchReason.INVALID_REDIRECT


@pytest.mark.parametrize("status", [300, 304, 305])
async def test_non_redirect_3xx_fails_with_status(status: int) -> None:
    with pytest.raises(FetchFailed) as caught:
        await _run({_clean(URL): _resp(status, headers={"Location": OTHER})})

    assert caught.value.http_status == status


async def test_stream_exceeding_cap_aborts() -> None:
    streams: list[_Body] = []
    body = _Body([b"a" * 60, b"b" * 60, b"c" * 60, b"d" * 60])

    with pytest.raises(FileTooLarge):
        await _run({_clean(URL): _resp(body=body, transport=streams)})

    assert body.reads == 2
    assert body.closed


async def test_body_of_exactly_the_cap_is_accepted() -> None:
    result = await _run({_clean(URL): _resp(body=b"a" * MAX_BYTES)})

    assert len(result.data) == MAX_BYTES


async def test_content_length_over_cap_fails_before_body() -> None:
    body = _Body([b"a" * 10])
    response = _resp(body=body, headers={**TEXT, "Content-Length": str(MAX_BYTES + 1)})

    with pytest.raises(FileTooLarge):
        await _run({_clean(URL): response})

    assert body.reads == 0
    assert body.closed


@pytest.mark.parametrize("encoding", ["gzip", "br", "deflate", "identity, gzip", "GZIP"])
async def test_compressed_response_rejected(encoding: str) -> None:
    with pytest.raises(FetchFailed) as caught:
        await _run({_clean(URL): _resp(headers={**TEXT, "Content-Encoding": encoding})})

    assert caught.value.reason is FetchReason.CONTENT_ENCODING


async def test_identity_content_encoding_accepted() -> None:
    result = await _run({_clean(URL): _resp(headers={**TEXT, "Content-Encoding": "identity"})})

    assert result.data == b"hello"


@pytest.mark.parametrize("content_type", ["image/png", "text/html", "", "garbage"])
async def test_unsupported_content_type_fails(content_type: str) -> None:
    headers = {"Content-Type": content_type} if content_type else {}
    with pytest.raises(UnsupportedMediaType):
        await _run({_clean(URL): _resp(headers=headers)})


async def test_octet_stream_rejected() -> None:
    with pytest.raises(UnsupportedMediaType):
        await _run({_clean(URL): _resp(headers={"Content-Type": "application/octet-stream"})})


async def test_empty_body_fails() -> None:
    with pytest.raises(EmptyFile):
        await _run({_clean(URL): _resp(body=b"")})


async def test_total_deadline_aborts_slow_drip() -> None:
    streams: list[_Body] = []
    hang = _Hang([])

    with pytest.raises(FetchTransient) as caught:
        await _run(
            {_clean(URL): _resp(body=hang, transport=streams)},
            settings=FetchSettings(total_timeout_s=0.05),
        )

    assert caught.value.reason is FetchReason.TIMEOUT
    assert hang.closed


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503, 504])
async def test_transient_statuses_raise_fetch_transient(status: int) -> None:
    with pytest.raises(FetchTransient) as caught:
        await _run({_clean(URL): _resp(status)})

    assert (caught.value.reason, caught.value.http_status) == (FetchReason.HTTP_STATUS, status)


@pytest.mark.parametrize("status", [400, 401, 403, 404, 410, 201, 204, 501])
async def test_permanent_statuses_raise_fetch_failed(status: int) -> None:
    with pytest.raises(FetchFailed) as caught:
        await _run({_clean(URL): _resp(status)})

    assert caught.value.code == "fetch_failed"
    assert caught.value.data == {"reason": "http_status", "http_status": status}


async def test_only_fixed_headers_sent_on_every_hop() -> None:
    transport = _Routes({_clean(URL): _redirect(OTHER), OTHER: _resp()})

    await _fetcher(transport).fetch(URL)

    for request, host in zip(transport.requests, [HOST, "cdn.example.org"], strict=True):
        assert {k.lower(): v for k, v in request.headers.items()} == {
            "host": host,
            "user-agent": FetchSettings().user_agent,
            "accept": "*/*",
            "accept-encoding": "identity",
        }
        assert request.method == "GET"


async def test_every_request_carries_all_four_timeouts() -> None:
    transport = _Routes({_clean(URL): _resp()})
    settings = FetchSettings(connect_timeout_s=2, read_timeout_s=7)

    await _fetcher(transport, settings=settings).fetch(URL)

    assert transport.requests[0].extensions["timeout"] == {
        "connect": 2,
        "read": 7,
        "write": 7,
        "pool": 2,
    }


async def test_every_response_is_closed_on_each_hop_and_on_failure() -> None:
    streams: list[_Body] = []
    routes: dict[str, Route | list[Route]] = {
        _clean(URL): _resp(302, b"", {"Location": OTHER}, transport=streams),
        OTHER: _resp(404, transport=streams),
    }

    with pytest.raises(FetchFailed):
        await _run(routes)

    assert len(streams) == 2
    assert all(s.closed for s in streams)


async def test_allowed_hosts_applies_to_redirect_hops() -> None:
    settings = FetchSettings(allowed_hosts=(HOST,))

    with pytest.raises(FetchBlocked):
        await _run({_clean(URL): _redirect(OTHER)}, settings=settings)


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (httpcore.ConnectTimeout("t"), FetchReason.TIMEOUT),
        (httpcore.ReadTimeout("t"), FetchReason.TIMEOUT),
        (httpcore.PoolTimeout("t"), FetchReason.TIMEOUT),
        (httpcore.ConnectError("refused"), FetchReason.CONNECT_FAILED),
        (httpcore.ConnectError("name resolution failed"), FetchReason.DNS_FAILED),
        (httpcore.ConnectError("name resolution is busy"), FetchReason.DNS_FAILED),
        (httpcore.ConnectError("name resolution is unavailable"), FetchReason.DNS_FAILED),
        (httpcore.ReadError("reset"), FetchReason.CONNECTION_LOST),
        (httpcore.RemoteProtocolError("closed"), FetchReason.CONNECTION_LOST),
    ],
)
async def test_raw_network_errors_classified_transient(
    error: Exception, reason: FetchReason
) -> None:
    with pytest.raises(FetchTransient) as caught:
        await _run({_clean(URL): error})

    assert caught.value.reason is reason


async def test_tls_failure_is_permanent() -> None:
    error = httpcore.ConnectError("handshake")
    error.__cause__ = ssl.SSLCertVerificationError("bad cert")

    with pytest.raises(FetchFailed) as caught:
        await _run({_clean(URL): error})

    assert caught.value.reason is FetchReason.TLS_ERROR


async def test_local_protocol_error_is_permanent() -> None:
    with pytest.raises(FetchFailed) as caught:
        await _run({_clean(URL): httpcore.LocalProtocolError("bad request")})

    assert caught.value.reason is FetchReason.PROTOCOL_ERROR


async def test_mid_body_failure_is_transient() -> None:
    body = _Body([b"abc"], then=httpcore.ReadError("reset"))

    with pytest.raises(FetchTransient) as caught:
        await _run({_clean(URL): _resp(body=body)})

    assert caught.value.reason is FetchReason.CONNECTION_LOST
    assert body.closed


async def test_client_visible_text_never_carries_host_or_reason() -> None:
    cases: list[Route] = [
        httpcore.ConnectError("name resolution failed"),
        _redirect("https://10.9.9.9/secret"),
        _resp(503),
    ]
    for route in cases:
        with pytest.raises((FetchBlocked, FetchFailed, FetchTransient)) as caught:
            await _run({_clean(URL): route})
        text = f"{caught.value.message} {caught.value.data}"
        assert HOST not in text
        assert "10.9.9.9" not in text
        assert "name resolution" not in text


async def test_full_url_never_logged() -> None:
    transport = _Routes(
        {
            _clean(URL): _redirect("https://cdn.example.org/p/q?k=v"),
            "https://cdn.example.org/p/q?k=v": _resp(404),
        }
    )

    with structlog.testing.capture_logs() as logs, pytest.raises(FetchFailed):
        await _fetcher(transport).fetch(URL)

    rendered = repr(logs)
    assert HOST in rendered
    assert "cdn.example.org" in rendered
    for leak in ("docs", "a.md", "token", "secret", "/p/q", "k=v"):
        assert leak not in rendered


async def test_rejected_url_log_has_no_url() -> None:
    with structlog.testing.capture_logs() as logs, pytest.raises(FetchBlocked):
        await _run({}, "http://files.example.com/secret/path?token=abc")

    rendered = repr(logs)
    assert "secret" not in rendered
    assert "token" not in rendered


# --- through the real guarded transport (scripted backend, fake DNS) -------------------------

PUBLIC = "8.8.8.8"
WIRE_OK = (
    b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 2\r\n"
    b"Connection: close\r\n\r\nhi"
)


def _guarded(resolver: Any, backend: ScriptedNetworkBackend) -> UrlFetcher:
    transport = guarded_transport(FetchSettings(), resolver=resolver, inner_backend=backend)
    return _fetcher(transport)


async def test_fetch_through_guarded_transport_dials_validated_address() -> None:
    backend = ScriptedNetworkBackend({PUBLIC: [WIRE_OK]})

    result = await _guarded(FakeResolver({HOST: [[PUBLIC]]}), backend).fetch(URL)

    assert (result.data, result.media_type) == (b"hi", MediaType.TEXT)
    assert [c.host for c in backend.connects] == [PUBLIC]


async def test_host_resolving_to_private_address_maps_to_fetch_blocked() -> None:
    backend = ScriptedNetworkBackend({"10.0.0.1": [WIRE_OK]})

    with pytest.raises(FetchBlocked):
        await _guarded(FakeResolver({HOST: [["10.0.0.1"]]}), backend).fetch(URL)

    assert backend.connects == []


async def test_redirect_hop_resolving_to_private_address_maps_to_fetch_blocked() -> None:
    redirect = (
        b"HTTP/1.1 302 Found\r\nLocation: https://cdn.example.org/x\r\nContent-Length: 0\r\n\r\n"
    )
    backend = ScriptedNetworkBackend({PUBLIC: [redirect], "127.0.0.1": [WIRE_OK]})
    resolver = FakeResolver({HOST: [[PUBLIC]], "cdn.example.org": [["127.0.0.1"]]})

    with pytest.raises(FetchBlocked):
        await _guarded(resolver, backend).fetch(URL)

    assert [c.host for c in backend.connects] == [PUBLIC]


async def test_dns_failure_through_real_resolver_is_transient_dns_failed() -> None:
    def failing(*_: object, **__: object) -> list[tuple[Any, ...]]:
        raise socket.gaierror(socket.EAI_NONAME, "unknown")

    resolver = GetAddrInfoResolver(max_threads=1, getaddrinfo=failing)
    backend = ScriptedNetworkBackend({})

    with pytest.raises(FetchTransient) as caught:
        await _guarded(resolver, backend).fetch(URL)
    resolver.close()

    assert caught.value.reason is FetchReason.DNS_FAILED


# --- additional coverage (qa-gatekeeper) -----------------------------------------------------


async def test_unparseable_redirect_location_fails_invalid_redirect() -> None:
    with pytest.raises(FetchFailed) as caught:
        await _run({_clean(URL): _redirect("https://cdn.example.org:notaport/x")})

    assert caught.value.reason is FetchReason.INVALID_REDIRECT


async def test_redirect_response_cookies_and_auth_not_replayed_on_next_hop() -> None:
    first = httpx.Response(
        302,
        headers={"Location": OTHER, "Set-Cookie": "sid=abc", "WWW-Authenticate": "Basic"},
        stream=_Body([]),
    )
    transport = _Routes({_clean(URL): first, OTHER: _resp()})

    await _fetcher(transport).fetch(URL)

    second = {k.lower() for k in transport.requests[1].headers}
    assert second == {"host", "user-agent", "accept", "accept-encoding"}


async def test_proxy_error_is_permanent_protocol_error() -> None:
    with pytest.raises(FetchFailed) as caught:
        await _run({_clean(URL): httpcore.ProxyError("proxy")})

    assert caught.value.reason is FetchReason.PROTOCOL_ERROR


async def test_aclose_closes_the_transport() -> None:
    class _Closable(_Routes):
        closed = False

        async def aclose(self) -> None:
            self.closed = True

    transport = _Closable({})

    await _fetcher(transport).aclose()

    assert transport.closed


async def test_from_settings_applies_the_same_settings_to_url_checks() -> None:
    settings = FetchSettings(allowed_hosts=(HOST,))
    fetcher = UrlFetcher.from_settings(settings, max_file_bytes=MAX_BYTES)

    try:
        with pytest.raises(FetchBlocked):  # host not allowed: refused before any socket opens
            await fetcher.fetch(OTHER)
    finally:
        await fetcher.aclose()


async def test_from_settings_fetcher_can_be_closed_twice() -> None:
    fetcher = UrlFetcher.from_settings(FetchSettings(), max_file_bytes=MAX_BYTES)

    await fetcher.aclose()
    await fetcher.aclose()
