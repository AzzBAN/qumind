"""The real readiness probes against live Postgres and Redis, including failure."""

import socket
from collections.abc import Iterator

import httpx
import pytest
from pydantic import SecretStr
from redis.asyncio import Redis
from testcontainers.community.redis import RedisContainer

from qumind.api.health import DatabaseCheck, ModelServerCheck, RedisCheck, _run_check
from qumind.core.config import ModelRoleSettings
from qumind.core.db.engine import create_engine
from qumind.core.db.session import Database
from tests.integration.conftest import DbUrls

pytestmark = pytest.mark.integration

REDIS_IMAGE = "redis:7-alpine"
REDIS_PORT = 6379


@pytest.fixture(scope="module")
def redis_url() -> Iterator[str]:
    with RedisContainer(REDIS_IMAGE) as container:
        host = container.get_container_host_ip()
        yield f"redis://{host}:{container.get_exposed_port(REDIS_PORT)}/0"


def _closed_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


async def test_database_check_passes_against_live_postgres(app_db: Database) -> None:
    await DatabaseCheck(app_db).check()


async def test_database_check_fails_when_postgres_unreachable(db_urls: DbUrls) -> None:
    dead = db_urls.app.replace(
        db_urls.app.split("@")[1].split("/")[0], f"127.0.0.1:{_closed_port()}"
    )
    database = Database(create_engine(SecretStr(dead), pool_size=1))
    try:
        assert await _run_check(DatabaseCheck(database)) is False
    finally:
        await database.dispose()


async def test_redis_check_passes_against_live_redis(redis_url: str) -> None:
    client = Redis.from_url(redis_url)
    try:
        await RedisCheck(client).check()
    finally:
        await client.aclose()


async def test_redis_check_fails_when_redis_unreachable() -> None:
    client = Redis.from_url(f"redis://127.0.0.1:{_closed_port()}/0")
    try:
        assert await _run_check(RedisCheck(client)) is False
    finally:
        await client.aclose()


def _role(base_url: str) -> ModelRoleSettings:
    return ModelRoleSettings(base_url=base_url, model="m")


async def test_model_server_check_passes_when_server_answers() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"data": []}))
    async with httpx.AsyncClient(transport=transport) as client:
        await ModelServerCheck("model:generator", _role("http://models/v1"), client).check()


async def test_model_server_check_treats_http_error_status_as_reachable() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(404))
    async with httpx.AsyncClient(transport=transport) as client:
        await ModelServerCheck("model:generator", _role("http://models/v1"), client).check()


async def test_model_server_check_fails_on_5xx() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(503))
    async with httpx.AsyncClient(transport=transport) as client:
        check = ModelServerCheck("model:generator", _role("http://models/v1"), client)
        assert await _run_check(check) is False


async def test_model_server_check_fails_when_server_unreachable() -> None:
    async with httpx.AsyncClient(timeout=1.0) as client:
        check = ModelServerCheck(
            "model:generator", _role(f"http://127.0.0.1:{_closed_port()}/v1"), client
        )
        assert await _run_check(check) is False
