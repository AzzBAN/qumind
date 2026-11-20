"""Per-client-app fixed-window rate limit (spec A8, plan P1-45)."""

import asyncio
import datetime as dt
import uuid

import httpx
import pytest
import structlog.testing
import time_machine

from qumind.api.app import create_app
from qumind.api.ratelimit import RateLimiter
from qumind.core.auth.errors import InvalidApiKey
from qumind.core.auth.schemas import ClientApp
from qumind.core.config import RateLimitSettings
from qumind.core.jobs.registry import PipelineRegistry
from tests.unit.api.conftest import (
    FakeDocuments,
    FakeJobs,
    FakeNamespaces,
    FakeReads,
    FakeRetrievals,
    FakeSimilarity,
    make_settings,
)

LIMIT = 3
WINDOW_S = 60
APP_A = uuid.UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
APP_B = uuid.UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")
KEYS = {"qmk_a": APP_A, "qmk_b": APP_B}
T0 = dt.datetime(2026, 11, 17, 9, 0, 10, tzinfo=dt.UTC)  # 10 s into a 60 s window


class TwoAppAuth:
    async def resolve_api_key(self, raw_key: str) -> ClientApp:
        app_id = KEYS.get(raw_key)
        if app_id is None:
            raise InvalidApiKey
        return ClientApp(id=app_id, name="n", created_at=T0)


class MemoryCounter:
    def __init__(self) -> None:
        self.counts: dict[str, int] = {}

    async def increment(self, key: str, ttl_s: int) -> int:
        self.counts[key] = self.counts.get(key, 0) + 1
        return self.counts[key]


class DownCounter:
    async def increment(self, key: str, ttl_s: int) -> int:
        msg = "redis://secret-host refused"
        raise ConnectionError(msg)


class HangingCounter:
    async def increment(self, key: str, ttl_s: int) -> int:
        await asyncio.Event().wait()
        return 0


def build_client(
    counter: MemoryCounter | DownCounter | HangingCounter,
    *,
    enabled: bool = True,
    timeout_s: float = 1.0,
) -> httpx.AsyncClient:
    limiter = RateLimiter(
        counter,
        RateLimitSettings(
            enabled=enabled, limit=LIMIT, window_s=WINDOW_S, check_timeout_s=timeout_s
        ),
    )
    app = create_app(
        make_settings(),
        auth=TwoAppAuth(),
        readiness=[],
        namespaces=FakeNamespaces(),
        documents=FakeDocuments(),
        reads=FakeReads(),
        jobs=FakeJobs(),
        retrievals=FakeRetrievals(),
        similarity=FakeSimilarity(),
        pipelines=PipelineRegistry(),
        rate_limiter=limiter,
    )
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@time_machine.travel(T0, tick=False)
async def test_requests_over_limit_return_429_with_retry_after() -> None:
    async with build_client(MemoryCounter()) as client:
        for _ in range(LIMIT):
            ok = await client.put("/v1/namespaces/ns", headers={"Authorization": "Bearer qmk_a"})
            assert ok.status_code == 200

        over = await client.put("/v1/namespaces/ns", headers={"Authorization": "Bearer qmk_a"})

    assert over.status_code == 429
    assert over.json()["code"] == "rate_limited"
    assert over.headers["Retry-After"] == "50"  # window ends at :01:00


@time_machine.travel(T0, tick=False)
async def test_limits_are_per_client_app() -> None:
    async with build_client(MemoryCounter()) as client:
        for _ in range(LIMIT):
            await client.put("/v1/namespaces/ns", headers={"Authorization": "Bearer qmk_a"})
        a_over = await client.put("/v1/namespaces/ns", headers={"Authorization": "Bearer qmk_a"})
        b_ok = await client.put("/v1/namespaces/ns", headers={"Authorization": "Bearer qmk_b"})

    assert a_over.status_code == 429
    assert b_ok.status_code == 200


async def test_limit_is_shared_across_namespaces_of_one_client_app() -> None:
    async with build_client(MemoryCounter()) as client:
        with time_machine.travel(T0, tick=False):
            for i in range(LIMIT):
                await client.put(f"/v1/namespaces/ns{i}", headers={"Authorization": "Bearer qmk_a"})
            over = await client.put(
                "/v1/namespaces/other", headers={"Authorization": "Bearer qmk_a"}
            )

    assert over.status_code == 429


async def test_counter_resets_when_the_window_rolls_over() -> None:
    async with build_client(MemoryCounter()) as client:
        headers = {"Authorization": "Bearer qmk_a"}
        with time_machine.travel(T0, tick=False):
            for _ in range(LIMIT + 1):
                await client.put("/v1/namespaces/ns", headers=headers)
        with time_machine.travel(T0 + dt.timedelta(seconds=50), tick=False):
            after = await client.put("/v1/namespaces/ns", headers=headers)

    assert after.status_code == 200


@time_machine.travel(T0, tick=False)
async def test_invalid_key_is_401_and_does_not_consume_quota() -> None:
    counter = MemoryCounter()
    async with build_client(counter) as client:
        response = await client.put("/v1/namespaces/ns", headers={"Authorization": "Bearer bad"})

    assert response.status_code == 401
    assert counter.counts == {}


@time_machine.travel(T0, tick=False)
async def test_disabled_limiter_never_limits_or_touches_redis() -> None:
    counter = MemoryCounter()
    async with build_client(counter, enabled=False) as client:
        statuses = [
            (
                await client.put("/v1/namespaces/ns", headers={"Authorization": "Bearer qmk_a"})
            ).status_code
            for _ in range(LIMIT + 2)
        ]

    assert statuses == [200] * (LIMIT + 2)
    assert counter.counts == {}


@time_machine.travel(T0, tick=False)
async def test_redis_down_fails_open_and_logs_a_warning(
    capsys: pytest.CaptureFixture[str],
) -> None:
    async with build_client(DownCounter()) as client:
        response = await client.put("/v1/namespaces/ns", headers={"Authorization": "Bearer qmk_a"})

    assert response.status_code == 200
    logged = capsys.readouterr().out
    assert "rate_limit_unavailable" in logged
    assert "secret-host" not in logged


async def test_hanging_redis_fails_open_within_the_bound_and_logs_a_warning() -> None:
    async with build_client(HangingCounter(), timeout_s=0.05) as client:
        with structlog.testing.capture_logs() as logs:
            async with asyncio.timeout(2):
                response = await client.put(
                    "/v1/namespaces/ns", headers={"Authorization": "Bearer qmk_a"}
                )

    assert response.status_code == 200
    assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["rate_limit_unavailable"]
