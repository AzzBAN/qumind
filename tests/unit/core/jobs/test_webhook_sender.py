"""``GuardedWebhookSender``: webhook delivery through its own egress policy (D30, R11)."""

import httpx
import pytest
import structlog.testing

from qumind.core.config import WebhookSettings
from qumind.core.jobs.webhook_sender import GuardedWebhookSender, SendFailure, WebhookSendFailed
from qumind.core.net import AddressPolicy, guarded_transport
from tests.fakes.network import FakeResolver, ScriptedNetworkBackend

HOST = "hooks.example.com"
PUBLIC = "8.8.8.8"
URL = f"https://{HOST}/in?token=SECRET-TOKEN"
OK_204 = b"HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n"
ERR_500 = b"HTTP/1.1 500 Oops\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
REDIRECT = b"HTTP/1.1 302 Found\r\nLocation: https://x.example.com/\r\nContent-Length: 0\r\n\r\n"
SETTINGS = WebhookSettings()


def _guarded(
    answers: dict[str, list[list[str]]], scripts: dict[str, list[bytes]]
) -> tuple[GuardedWebhookSender, ScriptedNetworkBackend]:
    backend = ScriptedNetworkBackend(scripts)
    transport = guarded_transport(
        SETTINGS.egress_settings(),
        resolver=FakeResolver(answers),
        policy=AddressPolicy.from_settings(SETTINGS.egress_settings()),
        inner_backend=backend,
    )
    return GuardedWebhookSender(transport, SETTINGS), backend


async def _post(sender: GuardedWebhookSender, url: str = URL) -> int:
    return await sender.post(url, body=b"{}", headers={"X-Qumind-Timestamp": "1"})


@pytest.mark.parametrize(
    ("response", "status"), [(OK_204, 204), (ERR_500, 500), (REDIRECT, 302)], ids=str
)
async def test_returns_the_status_and_never_follows_redirects(response: bytes, status: int) -> None:
    sender, backend = _guarded({HOST: [[PUBLIC]]}, {PUBLIC: [response]})

    assert await _post(sender) == status
    assert [c.host for c in backend.connects] == [PUBLIC]  # one dial, to the validated IP


async def test_sends_only_the_expected_headers() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200)

    sender = GuardedWebhookSender(httpx.MockTransport(handler), SETTINGS)

    await sender.post(
        URL, body=b'{"a":1}', headers={"X-Qumind-Timestamp": "7", "X-Qumind-Signature": "sha256=ab"}
    )

    request = seen[0]
    assert request.method == "POST"
    assert request.content == b'{"a":1}'
    assert request.headers["content-type"] == "application/json"
    assert request.headers["user-agent"] == SETTINGS.user_agent
    assert request.headers["accept-encoding"] == "identity"
    assert request.headers["x-qumind-timestamp"] == "7"
    assert request.headers["x-qumind-signature"] == "sha256=ab"
    assert "authorization" not in request.headers
    assert "cookie" not in request.headers


@pytest.mark.parametrize(
    "url",
    [
        f"http://{HOST}/in",
        f"https://{HOST}:8443/in",
        "https://localhost/in",
        "https://127.0.0.1/in",
        "https://user:pw@hooks.example.com/in",
    ],
    ids=["plain_http", "non_default_port", "localhost", "loopback_literal", "userinfo"],
)
async def test_urls_outside_the_policy_are_rejected_before_any_connection(url: str) -> None:
    sender, backend = _guarded({HOST: [[PUBLIC]]}, {PUBLIC: [OK_204]})

    with pytest.raises(WebhookSendFailed) as caught:
        await _post(sender, url)

    assert caught.value.reason is SendFailure.URL_REJECTED
    assert backend.connects == []


async def test_name_resolving_to_a_private_address_is_blocked() -> None:
    sender, backend = _guarded({HOST: [["10.0.0.5"]]}, {"10.0.0.5": [OK_204]})

    with pytest.raises(WebhookSendFailed) as caught:
        await _post(sender)

    assert caught.value.reason is SendFailure.BLOCKED
    assert backend.connects == []


async def test_unreachable_host_is_a_connect_failure() -> None:
    sender, _ = _guarded({HOST: [[PUBLIC]]}, {})

    with pytest.raises(WebhookSendFailed) as caught:
        await _post(sender)

    assert caught.value.reason is SendFailure.CONNECT_FAILED


async def test_configured_port_is_allowed() -> None:
    settings = WebhookSettings(allowed_ports=(443, 8443))
    egress = settings.egress_settings()
    backend = ScriptedNetworkBackend({PUBLIC: [OK_204]})
    transport = guarded_transport(
        egress,
        resolver=FakeResolver({HOST: [[PUBLIC]]}),
        policy=AddressPolicy.from_settings(egress),
        inner_backend=backend,
    )

    status = await GuardedWebhookSender(transport, settings).post(
        f"https://{HOST}:8443/in", body=b"{}", headers={}
    )

    assert (status, backend.connects[0].port) == (204, 8443)


async def test_full_url_never_logged() -> None:
    sender, _ = _guarded({HOST: [["10.0.0.5"]]}, {})

    with structlog.testing.capture_logs() as logs, pytest.raises(WebhookSendFailed):
        await _post(sender)

    assert "SECRET-TOKEN" not in repr(logs)


async def test_denied_cidr_is_refused() -> None:
    settings = WebhookSettings(deny_cidrs=("8.8.8.0/24",))
    egress = settings.egress_settings()
    backend = ScriptedNetworkBackend({PUBLIC: [OK_204]})
    transport = guarded_transport(
        egress,
        resolver=FakeResolver({HOST: [[PUBLIC]]}),
        policy=AddressPolicy.from_settings(egress),
        inner_backend=backend,
    )

    with pytest.raises(WebhookSendFailed) as caught:
        await GuardedWebhookSender(transport, settings).post(URL, body=b"{}", headers={})

    assert caught.value.reason is SendFailure.BLOCKED
    assert backend.connects == []
