"""Shared fixtures: settings, a fake key resolver, and an in-process ASGI client."""

import datetime as dt
import uuid
from collections.abc import AsyncIterator, Callable, Sequence

import httpx
import pytest
from pydantic import SecretStr

from qumind.api.app import create_app
from qumind.api.deps import ReadinessCheck
from qumind.core.auth.errors import InvalidApiKey
from qumind.core.auth.schemas import ClientApp
from qumind.core.config import Env, Settings

VALID_KEY = "qmk_valid"
CLIENT_APP_ID = uuid.UUID("11111111-1111-1111-1111-111111111111")


class FakeAuth:
    async def resolve_api_key(self, raw_key: str) -> ClientApp:
        if raw_key != VALID_KEY:
            raise InvalidApiKey
        return ClientApp(
            id=CLIENT_APP_ID, name="fake", created_at=dt.datetime(2026, 1, 1, tzinfo=dt.UTC)
        )


class FakeCheck:
    def __init__(self, name: str, *, fail: bool = False) -> None:
        self.name = name
        self._fail = fail

    async def check(self) -> None:
        if self._fail:
            msg = "connection refused to postgres://secret-host"
            raise ConnectionError(msg)


def make_settings(env: Env = Env.TEST, max_body: int = 1024) -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]  # pydantic-settings init kwarg
        env=env,
        database_url=SecretStr("postgresql+asyncpg://app:x@localhost/q"),
        admin_database_url=SecretStr("postgresql+asyncpg://admin:x@localhost/q"),
        redis_url=SecretStr("redis://localhost:6379/0"),
        api_key_pepper=SecretStr("p"),
        secret_encryption_key=SecretStr("k"),
        max_request_body_bytes=max_body,
    )


type ClientFactory = Callable[..., httpx.AsyncClient]


@pytest.fixture
async def make_client() -> AsyncIterator[ClientFactory]:
    clients: list[httpx.AsyncClient] = []

    def factory(
        *,
        env: Env = Env.TEST,
        max_body: int = 1024,
        checks: Sequence[ReadinessCheck] = (),
        raise_app_exceptions: bool = False,
    ) -> httpx.AsyncClient:
        app = create_app(make_settings(env, max_body), auth=FakeAuth(), readiness=checks)
        factory.app = app  # type: ignore[attr-defined]  # test convenience
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=raise_app_exceptions)
        client = httpx.AsyncClient(transport=transport, base_url="http://test")
        clients.append(client)
        return client

    yield factory
    for client in clients:
        await client.aclose()
