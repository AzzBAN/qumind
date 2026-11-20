"""Error envelope, exception mapping, validation mapping (D19), limits, auth, health."""

import re
from typing import Annotated

import httpx
import pytest
from fastapi import APIRouter, Depends, FastAPI
from pydantic import BaseModel, ConfigDict, Field

from qumind.api.deps import require_client_app
from qumind.api.errors import MODEL_UNAVAILABLE_RETRY_AFTER_S
from qumind.core.auth.schemas import ClientApp
from qumind.core.config import Env, ModelRole
from qumind.core.errors import ConflictError, PayloadTooLargeError, QumindError
from qumind.core.llm.errors import ModelUnavailable
from tests.unit.api.conftest import CLIENT_APP_ID, VALID_KEY, ClientFactory, FakeCheck

LEAKY_ERROR_TEXT = "boom password=hunter2 SELECT * FROM api_key"


class Payload(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    count: int = Field(ge=1, le=10)


class FrozenError(ConflictError):
    code = "namespace_frozen"
    default_message = "This namespace is frozen and cannot run jobs"


def add_test_routes(app: FastAPI) -> None:
    router = APIRouter()

    @router.post("/echo")
    async def echo(body: Payload) -> dict[str, int]:
        return {"count": body.count}

    @router.get("/frozen")
    async def frozen() -> None:
        raise FrozenError

    @router.get("/too-large")
    async def too_large() -> None:
        raise PayloadTooLargeError

    @router.get("/crash")
    async def crash() -> None:
        raise RuntimeError(LEAKY_ERROR_TEXT)

    @router.get("/domain-crash")
    async def domain_crash() -> None:
        raise QumindError

    @router.get("/model-down")
    async def model_down() -> None:
        raise ModelUnavailable(ModelRole.EMBEDDER, attempts=3)

    @router.get("/me")
    async def me(app_: Annotated[ClientApp, Depends(require_client_app)]) -> dict[str, str]:
        return {"client_app_id": str(app_.id)}

    app.include_router(router)


async def get_client(make_client: ClientFactory, **kwargs: object) -> httpx.AsyncClient:
    client = make_client(**kwargs)  # type: ignore[arg-type]  # forwarded test kwargs
    add_test_routes(make_client.app)  # type: ignore[attr-defined]
    return client


async def test_error_envelope_shape(make_client: ClientFactory) -> None:
    client = await get_client(make_client)

    resp = await client.get("/frozen")

    body = resp.json()
    assert resp.status_code == 409
    assert body["code"] == "namespace_frozen"
    assert body["message"] == "This namespace is frozen and cannot run jobs"
    assert set(body) <= {"code", "message", "system_message", "data", "server_time"}
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT[\d:.]+Z", body["server_time"])
    assert resp.headers["x-request-id"]


async def test_request_id_is_echoed_when_supplied(make_client: ClientFactory) -> None:
    client = await get_client(make_client)

    resp = await client.get("/frozen", headers={"X-Request-Id": "abc-123"})

    assert resp.headers["x-request-id"] == "abc-123"


@pytest.mark.parametrize(
    ("env", "expect_system_message"),
    [(Env.PRODUCTION, False), (Env.DEVELOPMENT, True), (Env.TEST, True)],
)
async def test_system_message_hidden_in_production(
    make_client: ClientFactory, env: Env, expect_system_message: bool
) -> None:
    client = await get_client(make_client, env=env)

    resp = await client.get("/crash")

    assert resp.status_code == 500
    assert ("system_message" in resp.json()) is expect_system_message


@pytest.mark.parametrize("path", ["/crash", "/domain-crash", "/me"])
async def test_message_never_contains_exception_text(make_client: ClientFactory, path: str) -> None:
    client = await get_client(make_client, env=Env.PRODUCTION)

    resp = await client.get(path)

    raw = resp.text
    assert "hunter2" not in raw
    assert "SELECT" not in raw
    assert "RuntimeError" not in raw
    assert resp.json()["message"]


async def test_payload_too_large_error_maps_to_413_envelope(make_client: ClientFactory) -> None:
    client = await get_client(make_client)

    resp = await client.get("/too-large")

    body = resp.json()
    assert resp.status_code == 413
    assert body["code"] == "payload_too_large"
    assert body["message"] == "The request is too large"


async def test_unhandled_error_returns_500_internal_error(make_client: ClientFactory) -> None:
    client = await get_client(make_client)

    resp = await client.get("/crash")

    assert resp.status_code == 500
    assert resp.json()["code"] == "internal_error"


async def test_model_unavailable_returns_503_with_retry_after(
    make_client: ClientFactory,
) -> None:
    client = await get_client(make_client, env=Env.PRODUCTION)

    resp = await client.get("/model-down")

    body = resp.json()
    assert resp.status_code == 503
    assert body["code"] == "model_unavailable"
    assert body["message"] == "The model service is temporarily unavailable"
    assert body["data"] == {"role": "embedder", "attempts": 3}
    assert "system_message" not in body
    assert resp.headers["retry-after"] == str(MODEL_UNAVAILABLE_RETRY_AFTER_S)
    assert int(resp.headers["retry-after"]) >= 1


async def test_unknown_route_returns_enveloped_404(make_client: ClientFactory) -> None:
    client = await get_client(make_client)

    resp = await client.get("/nope")

    assert resp.status_code == 404
    assert resp.json()["code"] == "not_found"


async def test_wrong_method_returns_enveloped_405(make_client: ClientFactory) -> None:
    client = await get_client(make_client)

    resp = await client.post("/frozen")

    body = resp.json()
    assert resp.status_code == 405
    assert body["code"] == "method_not_allowed"
    assert set(body) <= {"code", "message", "system_message", "data", "server_time"}
    assert {"code", "message", "server_time"} <= set(body)
    assert "GET" in resp.headers["allow"]


@pytest.mark.parametrize(
    "headers", [{}, {"Authorization": "Bearer wrong"}, {"Authorization": "Basic x"}]
)
async def test_missing_or_invalid_key_returns_401(
    make_client: ClientFactory, headers: dict[str, str]
) -> None:
    client = await get_client(make_client)

    resp = await client.get("/me", headers=headers)

    assert resp.status_code == 401
    assert resp.json()["code"] == "invalid_api_key"
    assert resp.headers["www-authenticate"] == "Bearer"


async def test_valid_key_resolves_client_app(make_client: ClientFactory) -> None:
    client = await get_client(make_client)

    resp = await client.get("/me", headers={"Authorization": f"Bearer {VALID_KEY}"})

    assert resp.status_code == 200
    assert resp.json() == {"client_app_id": str(CLIENT_APP_ID)}


async def test_oversized_body_returns_413(make_client: ClientFactory) -> None:
    client = await get_client(make_client, max_body=64)

    resp = await client.post("/echo", content=b'{"count": 1, "pad": "' + b"x" * 200 + b'"}')

    assert resp.status_code == 413
    assert resp.json()["code"] == "payload_too_large"


async def test_oversized_chunked_body_without_content_length_returns_413(
    make_client: ClientFactory,
) -> None:
    client = await get_client(make_client, max_body=64)

    async def stream() -> object:
        for _ in range(10):
            yield b"x" * 20

    resp = await client.post(
        "/echo", content=stream(), headers={"Content-Type": "application/json"}
    )

    assert resp.status_code == 413
    assert resp.json()["code"] == "payload_too_large"


async def test_unparseable_json_returns_400(make_client: ClientFactory) -> None:
    client = await get_client(make_client)

    resp = await client.post(
        "/echo", content=b"{not json", headers={"Content-Type": "application/json"}
    )

    assert resp.status_code == 400
    assert resp.json()["code"] == "malformed_request"


async def test_schema_violation_returns_422(make_client: ClientFactory) -> None:
    client = await get_client(make_client)

    resp = await client.post("/echo", json={"count": 999})

    body = resp.json()
    assert resp.status_code == 422
    assert body["code"] == "validation_error"
    assert body["data"]["errors"][0]["loc"] == ["body", "count"]
    assert body["data"]["reason"] == "input_schema_invalid"
    assert "999" not in resp.text


async def test_healthz_is_ok_without_auth(make_client: ClientFactory) -> None:
    client = await get_client(make_client)

    resp = await client.get("/healthz")

    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


async def test_readyz_returns_200_when_all_checks_pass(make_client: ClientFactory) -> None:
    client = await get_client(make_client, checks=[FakeCheck("database"), FakeCheck("redis")])

    resp = await client.get("/readyz")

    assert resp.status_code == 200
    assert resp.json()["checks"] == {"database": "ok", "redis": "ok"}


async def test_readyz_returns_503_when_db_down(make_client: ClientFactory) -> None:
    client = await get_client(
        make_client,
        env=Env.PRODUCTION,
        checks=[FakeCheck("database", fail=True), FakeCheck("redis")],
    )

    resp = await client.get("/readyz")

    body = resp.json()
    assert resp.status_code == 503
    assert body["code"] == "not_ready"
    assert body["data"]["checks"] == {"database": "unavailable", "redis": "ok"}
    assert "secret-host" not in resp.text
