import asyncio
import socket
import threading
from collections.abc import AsyncIterator

import httpcore
import httpx
import pytest
import structlog.testing

from qumind.core.config import FetchSettings
from qumind.core.net.errors import EgressBlocked
from qumind.core.net.policy import AddressPolicy
from qumind.core.net.transport import (
    GetAddrInfoResolver,
    GuardedNetworkBackend,
    guarded_transport,
)
from tests.fakes.network import OK_RESPONSE, FakeResolver, ScriptedNetworkBackend

HOST = "files.example.com"
PUBLIC = "8.8.8.8"


def _request(url: str = f"https://{HOST}/doc.pdf") -> httpx.Request:
    return httpx.Request("GET", url, extensions={"timeout": {"connect": 1, "read": 1}})


async def _get(transport: httpx.AsyncBaseTransport, request: httpx.Request) -> bytes:
    response = await transport.handle_async_request(request)
    body = await response.aread()
    await response.aclose()
    return body


def _transport(
    resolver: FakeResolver,
    backend: ScriptedNetworkBackend,
    policy: AddressPolicy | None = None,
) -> httpx.AsyncBaseTransport:
    return guarded_transport(
        FetchSettings(), resolver=resolver, policy=policy or AddressPolicy(), inner_backend=backend
    )


async def test_connects_to_validated_ip_literal_not_hostname() -> None:
    resolver = FakeResolver({HOST: [[PUBLIC]]})
    backend = ScriptedNetworkBackend({PUBLIC: [OK_RESPONSE]})

    body = await _get(_transport(resolver, backend), _request())

    assert body == b"ok"
    assert [(c.host, c.port) for c in backend.connects] == [(PUBLIC, 443)]


async def test_tls_server_hostname_is_original_host() -> None:
    resolver = FakeResolver({HOST: [[PUBLIC]]})
    backend = ScriptedNetworkBackend({PUBLIC: [OK_RESPONSE]})

    await _get(_transport(resolver, backend), _request())

    assert [t.server_hostname for t in backend.tls_calls] == [HOST]


async def test_rejects_when_any_resolved_address_is_blocked() -> None:
    resolver = FakeResolver({HOST: [[PUBLIC, "10.0.0.5"]]})
    backend = ScriptedNetworkBackend({PUBLIC: [OK_RESPONSE], "10.0.0.5": [OK_RESPONSE]})

    with pytest.raises(EgressBlocked):
        await _get(_transport(resolver, backend), _request())

    assert backend.connects == []


async def test_dns_rebinding_second_resolution_is_blocked() -> None:
    resolver = FakeResolver({HOST: [[PUBLIC], ["10.0.0.5"]]})
    backend = ScriptedNetworkBackend({PUBLIC: [OK_RESPONSE], "10.0.0.5": [OK_RESPONSE]})
    transport = _transport(resolver, backend)

    assert await _get(transport, _request()) == b"ok"
    with pytest.raises(EgressBlocked):
        await _get(transport, _request())

    assert [c.host for c in backend.connects] == [PUBLIC]


async def test_resolved_address_is_dialed_not_resolved_again() -> None:
    resolver = FakeResolver({HOST: [[PUBLIC]]})
    backend = ScriptedNetworkBackend({PUBLIC: [OK_RESPONSE]})

    await _get(_transport(resolver, backend), _request())

    assert resolver.calls == [(HOST, 443)]


async def test_disallowed_port_blocked_at_connect() -> None:
    resolver = FakeResolver({HOST: [[PUBLIC]]})
    backend = ScriptedNetworkBackend({PUBLIC: [OK_RESPONSE]})

    with pytest.raises(EgressBlocked):
        await _get(_transport(resolver, backend), _request(f"https://{HOST}:8443/x"))

    assert resolver.calls == []
    assert backend.connects == []


async def test_peer_address_rechecked_after_connect() -> None:
    resolver = FakeResolver({HOST: [[PUBLIC]]})
    backend = ScriptedNetworkBackend({PUBLIC: [OK_RESPONSE]}, peer_override=("10.0.0.5", 443))

    with pytest.raises(EgressBlocked):
        await _get(_transport(resolver, backend), _request())

    assert [s.closed for s in backend.streams] == [True]


async def test_proxy_environment_variables_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy", "HTTP_PROXY"):
        monkeypatch.setenv(name, "http://10.9.9.9:3128")
    resolver = FakeResolver({HOST: [[PUBLIC]]})
    backend = ScriptedNetworkBackend({PUBLIC: [OK_RESPONSE]})

    await _get(_transport(resolver, backend), _request())

    assert [c.host for c in backend.connects] == [PUBLIC]


async def test_guarded_transport_uses_guard_end_to_end() -> None:
    # No inner backend: the real httpcore backend is wrapped, and must never dial loopback.
    resolver = FakeResolver({HOST: [["127.0.0.1"]]})
    transport = guarded_transport(FetchSettings(), resolver=resolver, policy=AddressPolicy())

    with pytest.raises(EgressBlocked):
        await _get(transport, _request())
    await transport.aclose()


async def test_allowed_hosts_list_restricts_when_set() -> None:
    resolver = FakeResolver({HOST: [[PUBLIC]], "other.example.com": [[PUBLIC]]})
    backend = ScriptedNetworkBackend({PUBLIC: [OK_RESPONSE]})
    policy = AddressPolicy(allowed_hosts=frozenset({HOST}))
    transport = _transport(resolver, backend, policy)

    assert await _get(transport, _request()) == b"ok"
    with pytest.raises(EgressBlocked):
        await _get(transport, _request("https://other.example.com/x"))

    assert resolver.calls == [(HOST, 443)]


async def test_plain_http_request_refused_before_any_connection() -> None:
    resolver = FakeResolver({HOST: [[PUBLIC]]})
    backend = ScriptedNetworkBackend({PUBLIC: [OK_RESPONSE]})

    with pytest.raises(EgressBlocked):
        await _get(_transport(resolver, backend), _request(f"http://{HOST}/x"))

    assert resolver.calls == []
    assert backend.connects == []


async def test_ip_literal_host_skips_resolver_and_is_still_checked() -> None:
    resolver = FakeResolver({})
    backend = ScriptedNetworkBackend({PUBLIC: [OK_RESPONSE]})
    transport = _transport(resolver, backend)

    assert await _get(transport, _request(f"https://{PUBLIC}/x")) == b"ok"
    with pytest.raises(EgressBlocked):
        await _get(transport, _request("https://[::1]/x"))

    assert resolver.calls == []


async def test_empty_resolution_is_a_connect_error_not_a_block() -> None:
    resolver = FakeResolver({HOST: [[]]})
    backend = ScriptedNetworkBackend({})

    with pytest.raises(httpcore.ConnectError):
        await _get(_transport(resolver, backend), _request())


async def test_unparseable_resolver_answer_is_blocked() -> None:
    resolver = FakeResolver({HOST: [["not-an-ip"]]})
    backend = ScriptedNetworkBackend({})

    with pytest.raises(EgressBlocked):
        await _get(_transport(resolver, backend), _request())


async def test_falls_back_to_next_validated_address_on_connect_error() -> None:
    resolver = FakeResolver({HOST: [["1.1.1.1", PUBLIC]]})
    backend = ScriptedNetworkBackend({PUBLIC: [OK_RESPONSE]})  # 1.1.1.1 is unscripted

    assert await _get(_transport(resolver, backend), _request()) == b"ok"

    assert [c.host for c in backend.connects] == ["1.1.1.1", PUBLIC]


async def test_blocked_error_message_has_no_address_port_or_reason() -> None:
    resolver = FakeResolver({HOST: [["10.0.0.5"]]})
    backend = ScriptedNetworkBackend({})

    with pytest.raises(EgressBlocked) as excinfo:
        await _get(_transport(resolver, backend), _request())

    text = f"{excinfo.value.message} {excinfo.value.data} {excinfo.value}"
    assert "10.0.0.5" not in text
    assert "443" not in text
    assert HOST not in text


async def test_backend_connect_tcp_direct_blocks_disallowed_port() -> None:
    backend = GuardedNetworkBackend(
        resolver=FakeResolver({HOST: [[PUBLIC]]}),
        policy=AddressPolicy(),
        inner=ScriptedNetworkBackend({PUBLIC: [OK_RESPONSE]}),
    )

    with pytest.raises(EgressBlocked):
        await backend.connect_tcp(HOST, 22)


async def test_streaming_body_is_iterable_and_closeable() -> None:
    resolver = FakeResolver({HOST: [[PUBLIC]]})
    backend = ScriptedNetworkBackend({PUBLIC: [OK_RESPONSE]})
    transport = _transport(resolver, backend)

    response = await transport.handle_async_request(_request())
    chunks: AsyncIterator[bytes] = response.aiter_raw()
    body = b"".join([c async for c in chunks])
    await response.aclose()

    assert response.status_code == 200
    assert body == b"ok"


def _infos(*addresses: str) -> list[tuple[object, ...]]:
    return [(socket.AF_INET, 1, 6, "", (a, 443)) for a in addresses]


async def test_system_resolver_returns_unique_addresses_without_zone_ids() -> None:
    def fake(*_args: object, **_kwargs: object) -> list[tuple[object, ...]]:
        return [
            *_infos("8.8.8.8", "8.8.8.8"),
            (socket.AF_INET6, 1, 6, "", ("fe80::1%eth0", 443, 0, 2)),
        ]

    resolver = GetAddrInfoResolver(max_threads=1, getaddrinfo=fake)

    assert await resolver.resolve("example.com", 443) == ["8.8.8.8", "fe80::1"]
    resolver.close()


async def test_system_resolver_turns_dns_failure_into_connect_error() -> None:
    def failing(*_args: object, **_kwargs: object) -> list[object]:
        raise socket.gaierror(socket.EAI_NONAME, "unknown")

    resolver = GetAddrInfoResolver(max_threads=1, getaddrinfo=failing)

    with pytest.raises(httpcore.ConnectError):
        await resolver.resolve("nope.invalid", 443)
    resolver.close()


def _resolver_for_fetch_defaults() -> FakeResolver:
    return FakeResolver({HOST: [[PUBLIC]]})


async def test_missing_timeout_extension_defaults_from_settings() -> None:
    seen: list[dict[str, float | None]] = []
    backend = ScriptedNetworkBackend({PUBLIC: [OK_RESPONSE]})
    transport = guarded_transport(
        FetchSettings(connect_timeout_s=2, read_timeout_s=7),
        resolver=_resolver_for_fetch_defaults(),
        policy=AddressPolicy(),
        inner_backend=backend,
    )
    original = transport._pool.handle_async_request

    async def spy(request: httpcore.Request) -> httpcore.Response:
        seen.append(dict(request.extensions["timeout"]))
        return await original(request)

    transport._pool.handle_async_request = spy  # type: ignore[method-assign]  # test spy

    await _get(transport, httpx.Request("GET", f"https://{HOST}/x"))

    assert seen == [{"connect": 2, "read": 7, "write": 7, "pool": 2}]


async def test_partial_timeout_extension_is_filled_and_none_is_bounded() -> None:
    seen: list[dict[str, float | None]] = []
    backend = ScriptedNetworkBackend({PUBLIC: [OK_RESPONSE]})
    transport = guarded_transport(
        FetchSettings(connect_timeout_s=2, read_timeout_s=7),
        resolver=_resolver_for_fetch_defaults(),
        policy=AddressPolicy(),
        inner_backend=backend,
    )
    original = transport._pool.handle_async_request

    async def spy(request: httpcore.Request) -> httpcore.Response:
        seen.append(dict(request.extensions["timeout"]))
        return await original(request)

    transport._pool.handle_async_request = spy  # type: ignore[method-assign]  # test spy
    request = httpx.Request(
        "GET", f"https://{HOST}/x", extensions={"timeout": {"read": 1.5, "connect": None}}
    )

    await _get(transport, request)

    assert seen == [{"connect": 2, "read": 1.5, "write": 7, "pool": 2}]


async def test_resolver_wait_is_bounded_by_default_connect_timeout() -> None:
    class _Hanging:
        async def resolve(self, host: str, port: int) -> list[str]:
            await asyncio.Event().wait()
            return []

    backend = GuardedNetworkBackend(
        resolver=_Hanging(),
        policy=AddressPolicy(),
        inner=ScriptedNetworkBackend({}),
        default_timeout_s=0.01,
    )

    with pytest.raises(httpcore.ConnectTimeout):
        await backend.connect_tcp(HOST, 443)


async def test_missing_peer_address_fails_closed() -> None:
    class _NoPeerBackend(ScriptedNetworkBackend):
        async def connect_tcp(self, *args: object, **kwargs: object) -> httpcore.AsyncNetworkStream:
            stream = await super().connect_tcp(*args, **kwargs)  # type: ignore[arg-type]
            stream._peer = None  # type: ignore[attr-defined]  # simulate no peer info
            return stream

    inner = _NoPeerBackend({PUBLIC: [OK_RESPONSE]})
    backend = GuardedNetworkBackend(
        resolver=FakeResolver({HOST: [[PUBLIC]]}), policy=AddressPolicy(), inner=inner
    )

    with pytest.raises(httpcore.ConnectError):
        await backend.connect_tcp(HOST, 443)

    assert [s.closed for s in inner.streams] == [True]


async def test_unix_socket_connections_are_refused() -> None:
    backend = GuardedNetworkBackend(
        resolver=FakeResolver({}), policy=AddressPolicy(), inner=ScriptedNetworkBackend({})
    )

    with pytest.raises(httpcore.UnsupportedProtocol):
        await backend.connect_unix_socket("/var/run/docker.sock")


async def test_sleep_is_passed_through_to_inner_backend() -> None:
    slept: list[float] = []

    class _Inner(ScriptedNetworkBackend):
        async def sleep(self, seconds: float) -> None:
            slept.append(seconds)

    backend = GuardedNetworkBackend(
        resolver=FakeResolver({}), policy=AddressPolicy(), inner=_Inner({})
    )

    await backend.sleep(0.25)

    assert slept == [0.25]


async def test_pool_is_plain_connection_pool_even_with_proxy_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HTTPS_PROXY", "http://10.9.9.9:3128")
    monkeypatch.setenv("ALL_PROXY", "socks5://10.9.9.9:1080")

    transport = guarded_transport(
        FetchSettings(), resolver=FakeResolver({}), policy=AddressPolicy()
    )

    assert type(transport._pool) is httpcore.AsyncConnectionPool
    await transport.aclose()


@pytest.mark.parametrize("failure", [UnicodeError("bad label"), OSError("resolver down")])
async def test_system_resolver_failures_fail_closed_as_connect_error(failure: Exception) -> None:
    def failing(*_args: object, **_kwargs: object) -> list[object]:
        raise failure

    resolver = GetAddrInfoResolver(max_threads=1, getaddrinfo=failing)

    with pytest.raises(httpcore.ConnectError):
        await resolver.resolve("example.com", 443)
    resolver.close()


class _BlockingLookup:
    """A fake ``getaddrinfo`` that blocks its thread until ``release`` is set."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.thread_names: list[str] = []

    def __call__(self, *_args: object, **_kwargs: object) -> list[tuple[object, ...]]:
        self.thread_names.append(threading.current_thread().name)
        assert self.release.wait(timeout=10), "test never released the lookup"
        return _infos("8.8.8.8")


def _join_workers(resolver: GetAddrInfoResolver) -> None:
    resolver._executor.shutdown(wait=True)  # joins workers, so done-callbacks have run


async def test_resolver_does_not_use_default_executor() -> None:
    lookup = _BlockingLookup()
    lookup.release.set()
    resolver = GetAddrInfoResolver(max_threads=1, getaddrinfo=lookup)

    await resolver.resolve("example.com", 443)

    assert [n.startswith("qumind-dns") for n in lookup.thread_names] == [True]
    assert getattr(asyncio.get_running_loop(), "_default_executor", None) is None
    resolver.close()


async def test_timed_out_lookup_keeps_its_slot_until_thread_finishes() -> None:
    lookup = _BlockingLookup()
    resolver = GetAddrInfoResolver(max_threads=2, getaddrinfo=lookup)

    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.01):
            await resolver.resolve("example.com", 443)

    assert resolver.in_flight == 1  # the awaiting caller is gone; the thread is not
    lookup.release.set()
    _join_workers(resolver)
    assert resolver.in_flight == 0


async def test_resolver_fails_fast_when_all_slots_are_busy() -> None:
    lookup = _BlockingLookup()
    resolver = GetAddrInfoResolver(max_threads=2, getaddrinfo=lookup)
    busy = [asyncio.create_task(resolver.resolve(f"h{i}.example.com", 443)) for i in range(2)]
    await asyncio.sleep(0)  # let both submit; no waiting on DNS

    with pytest.raises(httpcore.ConnectError) as excinfo:
        await resolver.resolve("third.example.com", 443)

    assert "example.com" not in str(excinfo.value)
    assert resolver.in_flight == 2
    lookup.release.set()
    await asyncio.gather(*busy)
    _join_workers(resolver)


async def test_busy_resolver_logs_host_and_reason_only() -> None:
    lookup = _BlockingLookup()
    resolver = GetAddrInfoResolver(max_threads=1, getaddrinfo=lookup)
    busy = asyncio.create_task(resolver.resolve("first.example.com", 443))
    await asyncio.sleep(0)

    with structlog.testing.capture_logs() as logs, pytest.raises(httpcore.ConnectError):
        await resolver.resolve("second.example.com", 443)

    assert logs == [
        {"event": "dns_capacity_exhausted", "host": "second.example.com", "log_level": "warning"}
    ]
    lookup.release.set()
    await busy
    _join_workers(resolver)


async def test_slot_released_after_normal_completion_and_after_getaddrinfo_error() -> None:
    outcomes: list[object] = [_infos("8.8.8.8"), socket.gaierror(socket.EAI_NONAME, "x")]

    def lookup(*_args: object, **_kwargs: object) -> list[tuple[object, ...]]:
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome  # type: ignore[return-value]  # scripted list

    resolver = GetAddrInfoResolver(max_threads=1, getaddrinfo=lookup)

    assert await resolver.resolve("a.example.com", 443) == ["8.8.8.8"]
    with pytest.raises(httpcore.ConnectError):
        await resolver.resolve("b.example.com", 443)
    # Done-callbacks run on the worker after the future resolves; wait for them to settle.
    resolver._executor.shutdown(wait=True)

    assert resolver.in_flight == 0


async def test_close_shuts_down_executor() -> None:
    resolver = GetAddrInfoResolver(max_threads=1, getaddrinfo=_BlockingLookup())

    resolver.close()

    with pytest.raises(httpcore.ConnectError):
        await resolver.resolve("example.com", 443)
    assert resolver.in_flight == 0


async def test_transport_closes_the_default_resolver_it_created() -> None:
    transport = guarded_transport(FetchSettings(), policy=AddressPolicy())
    resolver = transport._resolver
    assert isinstance(resolver, GetAddrInfoResolver)

    await transport.aclose()

    with pytest.raises(httpcore.ConnectError):
        await resolver.resolve("example.com", 443)


async def test_transport_leaves_an_injected_resolver_open() -> None:
    resolver = GetAddrInfoResolver(max_threads=1, getaddrinfo=lambda *_a, **_k: _infos("8.8.8.8"))
    transport = guarded_transport(FetchSettings(), resolver=resolver, policy=AddressPolicy())

    await transport.aclose()

    assert await resolver.resolve("example.com", 443) == ["8.8.8.8"]
    resolver.close()
