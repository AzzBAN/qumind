"""Scripted network doubles for the egress guard: no sockets, no DNS.

``ScriptedNetworkBackend`` plays the inner ``httpcore`` backend: connections are keyed by the
dialed IP literal, serve canned response bytes through ``httpcore.AsyncMockStream``, and
record what the guard asked for. ``FakeResolver`` answers per call, so a test can script a
DNS-rebinding sequence.
"""

import ssl
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpcore
from httpcore import AsyncMockStream, AsyncNetworkBackend, AsyncNetworkStream

OK_RESPONSE = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"


@dataclass(frozen=True, slots=True)
class ConnectCall:
    host: str
    port: int


@dataclass(frozen=True, slots=True)
class TlsCall:
    server_hostname: str | None


class FakeResolver:
    """``answers`` maps a host to a list of per-call answers; the last answer repeats."""

    def __init__(self, answers: Mapping[str, Sequence[Sequence[str]]]) -> None:
        self._answers = {host: list(seq) for host, seq in answers.items()}
        self.calls: list[tuple[str, int]] = []

    async def resolve(self, host: str, port: int) -> Sequence[str]:
        self.calls.append((host, port))
        seq = self._answers[host]
        return seq.pop(0) if len(seq) > 1 else seq[0]


class _ScriptedStream(AsyncMockStream):
    def __init__(
        self,
        buffer: list[bytes],
        backend: "ScriptedNetworkBackend",
        peer: tuple[str, int],
    ) -> None:
        super().__init__(buffer)
        self._backend = backend
        self._peer = peer
        self.closed = False

    async def start_tls(
        self,
        ssl_context: ssl.SSLContext,
        server_hostname: str | None = None,
        timeout: float | None = None,  # noqa: ASYNC109  # httpcore signature
    ) -> AsyncNetworkStream:
        self._backend.tls_calls.append(TlsCall(server_hostname))
        return self

    async def aclose(self) -> None:
        self.closed = True
        await super().aclose()

    def get_extra_info(self, info: str) -> Any:
        if info == "server_addr":
            return self._peer
        return super().get_extra_info(info)


class ScriptedNetworkBackend(AsyncNetworkBackend):
    """Serves ``scripts[ip]`` (one response buffer list per connection) for each dialed IP.

    Dialing an unscripted address raises ``httpcore.ConnectError``. ``peer_override`` makes the
    stream report a different connected address, to exercise the post-connect re-check.
    """

    def __init__(
        self,
        scripts: Mapping[str, Iterable[bytes]],
        *,
        peer_override: tuple[str, int] | None = None,
    ) -> None:
        self._scripts = {ip: list(buf) for ip, buf in scripts.items()}
        self._peer_override = peer_override
        self.connects: list[ConnectCall] = []
        self.tls_calls: list[TlsCall] = []
        self.streams: list[_ScriptedStream] = []

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,  # noqa: ASYNC109  # httpcore signature
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> AsyncNetworkStream:
        self.connects.append(ConnectCall(host, port))
        if host not in self._scripts:
            msg = f"unscripted dial: {host}"
            raise httpcore.ConnectError(msg)
        stream = _ScriptedStream(
            list(self._scripts[host]), self, self._peer_override or (host, port)
        )
        self.streams.append(stream)
        return stream

    async def sleep(self, seconds: float) -> None:
        return None
