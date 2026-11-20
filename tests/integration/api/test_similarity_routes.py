"""``POST /v1/namespaces/{ns}/similarity/pairs`` against real Postgres + fake model server (P2B-09).

Runs through the non-owner app DB role (RLS active) and verifies real ``usage_event`` rows
with ``source = 'request'`` (D36), namespace isolation, frozen rejection (O35), 422 limits,
503 ``model_unavailable`` with ``Retry-After``, and per-client-app rate limiting.
"""

import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx
import pytest
from sqlalchemy import text

from qumind.api.ratelimit import RateLimiter
from qumind.core.config import (
    ModelRetrySettings,
    ModelRole,
    ModelRoleSettings,
    RateLimitSettings,
    SimilaritySettings,
)
from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.ingestion.commands import DocumentCommands
from qumind.core.jobs.queue import InMemoryTaskQueue
from qumind.core.llm.embedder import Embedder
from qumind.core.llm.gateway import ModelGateway
from qumind.core.metering.service import MeteringService
from tests.fakes.model_server import DEFAULT_BASE_URL, FakeModelServer, HttpError
from tests.integration.api.conftest import (
    SeedApp,
    SeededApp,
    build_app,
    similarity_wiring,
)
from tests.integration.seeding import owner_engine, seed_namespace, set_namespace_status
from tests.support.postgres import DbUrls
from tests.unit.api.test_ratelimit import MemoryCounter

pytestmark = pytest.mark.integration

URL = "/v1/namespaces/ns/similarity/pairs"
EMBEDDER_MODEL = "fake-embedder"
EMBEDDING_DIMENSIONS = 16
MAX_TEXTS = 4
MAX_TEXT_CHARS = 40
MAX_TOTAL_CHARS = 100
MAX_PAIRS = 250


async def _instant_sleep(_seconds: float) -> None:
    pass


@dataclass(frozen=True, slots=True)
class World:
    app: SeededApp
    namespace_id: uuid.UUID


@dataclass(frozen=True, slots=True)
class Stack:
    client: httpx.AsyncClient
    server: FakeModelServer


def _make_similarity_stack(
    app_db: Database,
    commands: DocumentCommands,
    queue: InMemoryTaskQueue,
    *,
    rate_limiter: RateLimiter | None = None,
) -> tuple[FakeModelServer, httpx.AsyncClient, httpx.AsyncClient]:
    server = FakeModelServer.with_default_models(embedding_dimensions=EMBEDDING_DIMENSIONS)
    model_http = server.client(timeout=None)
    models = {
        ModelRole.EMBEDDER: ModelRoleSettings(
            base_url=DEFAULT_BASE_URL,
            model=EMBEDDER_MODEL,
            input_cost_micros_per_1m_tokens=1_000_000,
        )
    }
    gateway = ModelGateway(
        models=models,
        retry=ModelRetrySettings(
            max_attempts=2,
            backoff_multiplier_s=0.0,
            backoff_max_s=0.0,
            backoff_jitter_s=0.0,
        ),
        client=model_http,
        sleep=_instant_sleep,
    )
    embedder = Embedder(gateway, dimensions=EMBEDDING_DIMENSIONS)
    metering = MeteringService(app_db, models, "USD")
    limits = SimilaritySettings(
        max_texts=MAX_TEXTS,
        max_text_chars=MAX_TEXT_CHARS,
        max_total_chars=MAX_TOTAL_CHARS,
        max_pairs=MAX_PAIRS,
    )
    app = build_app(
        app_db,
        commands,
        queue,
        embedding_model=EMBEDDER_MODEL,
        similarity=similarity_wiring(app_db, embedder, settings=limits, metering=metering),
        rate_limiter=rate_limiter,
    )
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    api_client = httpx.AsyncClient(transport=transport, base_url="http://test")
    return server, model_http, api_client


@pytest.fixture
async def stack(
    app_db: Database, commands: DocumentCommands, queue: InMemoryTaskQueue
) -> AsyncIterator[Stack]:
    server, model_http, api_client = _make_similarity_stack(app_db, commands, queue)
    try:
        yield Stack(client=api_client, server=server)
    finally:
        await api_client.aclose()
        await model_http.aclose()


@pytest.fixture
async def world(seed_app: SeedApp, migrated_db: DbUrls) -> World:
    app = await seed_app("owner")
    async with owner_engine(migrated_db) as eng:
        ns = await seed_namespace(eng, app.client_app_id, "ns")
    return World(app=app, namespace_id=ns)


async def _usage_rows(app_db: Database, namespace_id: uuid.UUID) -> list[dict[str, Any]]:
    async with app_db.unit_of_work(RlsContext(namespace_id=namespace_id)) as session:
        result = await session.execute(
            text(
                "SELECT source, request_id, job_id, document_id, role, model, outcome, "
                "input_tokens, cost_micros "
                "FROM usage_event WHERE namespace_id = :ns ORDER BY created_at"
            ),
            {"ns": namespace_id},
        )
        return [dict(row) for row in result.mappings().all()]


async def test_similarity_route_returns_pairs(stack: Stack, world: World) -> None:
    within = await stack.client.post(
        URL,
        json={
            "texts": [
                "photosynthesis converts sunlight",
                "photosynthesis converts sunlight",
                "volcanic basalt rock",
            ],
            "min_score": 0.9,
        },
        headers=world.app.headers,
    )
    cross = await stack.client.post(
        URL,
        json={
            "texts": ["photosynthesis converts sunlight", "volcanic basalt rock"],
            "against": ["volcanic basalt rock"],
            "min_score": 0.9,
        },
        headers=world.app.headers,
    )

    assert within.status_code == 200, within.text
    within_body = within.json()
    assert within_body["embedding_model"] == EMBEDDER_MODEL
    assert [(p["a"], p["b"]) for p in within_body["pairs"]] == [(0, 1)]
    assert within_body["pairs"][0]["score"] == pytest.approx(1.0)

    assert cross.status_code == 200, cross.text
    cross_body = cross.json()
    assert cross_body["embedding_model"] == EMBEDDER_MODEL
    assert [(p["a"], p["b"]) for p in cross_body["pairs"]] == [(1, 0)]
    assert cross_body["pairs"][0]["score"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("payload", "expected_reason"),
    [
        ({"texts": ["a", "b", "c", "d", "e"], "min_score": 0.5}, "too_many_texts"),
        ({"texts": ["x" * (MAX_TEXT_CHARS + 1), "ok"], "min_score": 0.5}, "text_too_long"),
        ({"texts": ["x" * 35, "y" * 35, "z" * 35], "min_score": 0.5}, "total_too_large"),
        (
            {"texts": ["a", "b"], "min_score": 0.5, "max_pairs": MAX_PAIRS + 1},
            "max_pairs_too_large",
        ),
        ({"texts": ["a", "b"]}, "input_schema_invalid"),
    ],
)
async def test_similarity_route_rejects_oversize_request_with_422(
    stack: Stack, world: World, payload: dict[str, Any], expected_reason: str
) -> None:
    response = await stack.client.post(URL, json=payload, headers=world.app.headers)

    assert response.status_code == 422, response.text
    body = response.json()
    assert body["code"] == "validation_error"
    assert body["data"]["reason"] == expected_reason
    assert stack.server.requests == ()


async def test_similarity_route_frozen_namespace_returns_409(
    stack: Stack, world: World, migrated_db: DbUrls, app_db: Database
) -> None:
    async with owner_engine(migrated_db) as eng:
        await set_namespace_status(eng, world.app.client_app_id, world.namespace_id, "frozen")

    response = await stack.client.post(
        URL,
        json={"texts": ["alpha", "beta"], "min_score": 0.5},
        headers=world.app.headers,
    )

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "namespace_frozen"
    assert stack.server.requests == ()
    assert await _usage_rows(app_db, world.namespace_id) == []


async def test_similarity_route_other_client_app_namespace_returns_404(
    stack: Stack, world: World, seed_app: SeedApp, migrated_db: DbUrls, app_db: Database
) -> None:
    other = await seed_app("other")

    foreign = await stack.client.post(
        URL,
        json={"texts": ["alpha", "beta"], "min_score": 0.5},
        headers=other.headers,
    )

    assert foreign.status_code == 404, foreign.text
    assert foreign.json()["code"] == "namespace_not_found"
    assert stack.server.requests == ()

    async with owner_engine(migrated_db) as eng:
        await set_namespace_status(eng, world.app.client_app_id, world.namespace_id, "purging")

    purging = await stack.client.post(
        URL,
        json={"texts": ["alpha", "beta"], "min_score": 0.5},
        headers=world.app.headers,
    )

    assert purging.status_code == 404, purging.text
    assert purging.json()["code"] == "namespace_not_found"
    assert stack.server.requests == ()
    assert await _usage_rows(app_db, world.namespace_id) == []


async def test_similarity_route_model_unavailable_returns_503_with_retry_after(
    stack: Stack, world: World
) -> None:
    stack.server.script(EMBEDDER_MODEL, HttpError(503), HttpError(503))

    response = await stack.client.post(
        URL,
        json={"texts": ["alpha", "beta"], "min_score": 0.5},
        headers=world.app.headers,
    )

    assert response.status_code == 503, response.text
    assert response.json()["code"] == "model_unavailable"
    assert int(response.headers["retry-after"]) >= 1


async def test_similarity_route_records_request_usage(
    stack: Stack, world: World, app_db: Database
) -> None:
    response = await stack.client.post(
        URL,
        json={"texts": ["alpha beta gamma", "alpha beta delta"], "min_score": 0.5},
        headers=world.app.headers,
    )

    assert response.status_code == 200, response.text
    header_request_id = uuid.UUID(response.headers["x-request-id"])
    rows = await _usage_rows(app_db, world.namespace_id)
    assert len(rows) == 1
    row = rows[0]
    assert row["source"] == "request"
    assert row["request_id"] == header_request_id
    assert row["job_id"] is None
    assert row["document_id"] is None
    assert row["role"] == "embedder"
    assert row["model"] == EMBEDDER_MODEL
    assert row["outcome"] == "succeeded"
    assert row["input_tokens"] > 0
    assert row["cost_micros"] > 0


async def test_similarity_route_is_rate_limited(
    app_db: Database,
    commands: DocumentCommands,
    queue: InMemoryTaskQueue,
    world: World,
) -> None:
    limiter = RateLimiter(MemoryCounter(), RateLimitSettings(enabled=True, limit=1, window_s=60))
    server, model_http, api_client = _make_similarity_stack(
        app_db, commands, queue, rate_limiter=limiter
    )
    try:
        first = await api_client.post(
            URL,
            json={"texts": ["alpha", "beta"], "min_score": 0.5},
            headers=world.app.headers,
        )
        second = await api_client.post(
            URL,
            json={"texts": ["alpha", "beta"], "min_score": 0.5},
            headers=world.app.headers,
        )
    finally:
        await api_client.aclose()
        await model_http.aclose()

    assert first.status_code == 200, first.text
    assert second.status_code == 429, second.text
    assert second.json()["code"] == "rate_limited"
    assert int(second.headers["retry-after"]) >= 1
    assert len(server.requests) == 1
