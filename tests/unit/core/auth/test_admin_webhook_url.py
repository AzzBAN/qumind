"""``set_webhook`` validates with the webhook egress policy (D30), before touching the database."""

import uuid

import pytest
from pydantic import SecretStr

from qumind.core.auth.admin_service import AdminAuthService
from qumind.core.auth.errors import InvalidWebhookUrl
from qumind.core.config import WebhookSettings
from qumind.core.net import AddressPolicy
from tests.unit.core.jobs.webhook_rig import ENCRYPTION_KEY


def _no_database() -> object:
    raise AssertionError("the URL must be rejected before any database access")


def _service(settings: WebhookSettings | None = None) -> AdminAuthService:
    policy = AddressPolicy.from_settings((settings or WebhookSettings()).egress_settings())
    return AdminAuthService(
        _no_database,  # type: ignore[arg-type]
        SecretStr("pepper"),
        ENCRYPTION_KEY,
        webhook_policy=policy,
    )


@pytest.mark.parametrize(
    "url",
    [
        "http://hooks.example.com/in",
        "ftp://hooks.example.com/in",
        "https://hooks.example.com:8443/in",
        "https://user:pw@hooks.example.com/in",
        "https:///in",
        "https://localhost/in",
        "https://127.0.0.1/in",
        "not a url",
    ],
)
async def test_set_webhook_rejects_urls_the_delivery_policy_would_refuse(url: str) -> None:
    with pytest.raises(InvalidWebhookUrl):
        await _service().set_webhook(uuid.uuid4(), url)


async def test_set_webhook_accepts_a_configured_port_past_validation() -> None:
    service = _service(WebhookSettings(allowed_ports=(443, 8443)))

    with pytest.raises(AssertionError, match="before any database access"):
        await service.set_webhook(uuid.uuid4(), "https://hooks.example.com:8443/in")
