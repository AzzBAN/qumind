"""``POST /v1/namespaces/{ns}/similarity/pairs`` over the real use case + fake model server."""

import datetime as dt
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, cast

import httpx
import pytest
from structlog.testing import capture_logs

from qumind.api.app import create_app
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
from qumind.core.jobs.registry import PipelineRegistry
from qumind.core.jobs.similarity import SimilarityOperations
from qumind.core.llm.embedder import Embedder
from qumind.core.llm.gateway import ModelGateway
from qumind.core.llm.usage import UsageRecorder
from qumind.core.metering.schemas import RequestUsage, UsageSourceRef
from qumind.core.similarity.service import SimilarityService
from qumind.core.tenancy.errors import NamespaceNotFound
from qumind.core.tenancy.models import NamespaceStatus
from qumind.core.tenancy.schemas import NamespaceRead
from qumind.core.usage_types import ModelCallUsage
from tests.fakes.model_server import DEFAULT_BASE_URL, FakeModelServer, HttpError
from tests.unit.api.conftest import (
    VALID_KEY,
    FakeAuth,
    FakeDocuments,
    FakeJobs,
    FakeNamespaces,
    FakeReads,
    FakeRetrievals,
    make_settings,
)
from tests.unit.api.test_ratelimit import MemoryCounter

HEADERS = {"Authorization": f"Bearer {VALID_KEY}"}
URL = "/v1/namespaces/ns/similarity/pairs"
FROZEN_URL = "/v1/namespaces/frozen/similarity/pairs"
MISSING_URL = "/v1/namespaces/other-ns/similarity/pairs"
NAMESPACE_ID = uuid.UUID(int=42)
EMBEDDER_MODEL = "fake-embedder"
EMBEDDING_DIMENSIONS = 16
MAX_TEXTS = 3
MAX_TEXT_CHARS = 25
MAX_TOTAL_CHARS = 40
MAX_PAIRS = 250


class FakeDatabase:
    @asynccontextmanager
    async def unit_of_work(self, context: RlsContext) -> AsyncIterator[object]:
        yield object()


class FakeNamespaceLookup:
    async def get_by_external_key(
        self, session: object, client_app_id: uuid.UUID, key: str
    ) -> NamespaceRead:
        if key == "other-ns":
            raise NamespaceNotFound
        return NamespaceRead(
            id=NAMESPACE_ID,
            client_app_id=client_app_id,
            external_key=key,
            status=NamespaceStatus.FROZEN if key == "frozen" else NamespaceStatus.ACTIVE,
            created_at=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
        )


class RecordingMetering:
    def __init__(self) -> None:
        self.events: list[tuple[UsageSourceRef, ModelCallUsage]] = []

    def recorder_for(self, source: UsageSourceRef) -> UsageRecorder:
        events = self.events

        class _Bound:
            async def record(self, usage: ModelCallUsage) -> None:
                events.append((source, usage))

        return _Bound()


async def _instant_sleep(_seconds: float) -> None:
    pass


class Rig:
    def __init__(
        self,
        *,
        rate_limiter: RateLimiter | None = None,
        limits: SimilaritySettings | None = None,
    ) -> None:
        self.server = FakeModelServer.with_default_models(embedding_dimensions=EMBEDDING_DIMENSIONS)
        self.metering = RecordingMetering()
        self.rate_limiter = rate_limiter
        self.limits = limits or SimilaritySettings(
            max_texts=MAX_TEXTS,
            max_text_chars=MAX_TEXT_CHARS,
            max_total_chars=MAX_TOTAL_CHARS,
            max_pairs=MAX_PAIRS,
        )

    @asynccontextmanager
    async def client(self) -> AsyncIterator[httpx.AsyncClient]:
        async with self.server.client(timeout=None) as model_http:
            gateway = ModelGateway(
                models={
                    ModelRole.EMBEDDER: ModelRoleSettings(
                        base_url=DEFAULT_BASE_URL, model=EMBEDDER_MODEL
                    )
                },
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
            ops = SimilarityOperations(
                cast(Database, FakeDatabase()),
                SimilarityService(embedder, self.limits),
                self.metering,
                namespaces=cast(Any, FakeNamespaceLookup()),
            )
            app = create_app(
                make_settings(max_body=64 * 1024),
                auth=FakeAuth(),
                readiness=[],
                namespaces=FakeNamespaces(),
                documents=FakeDocuments(),
                reads=FakeReads(),
                jobs=FakeJobs(),
                retrievals=FakeRetrievals(),
                similarity=ops,
                pipelines=PipelineRegistry(),
                rate_limiter=self.rate_limiter,
            )
            transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                yield client


async def test_similarity_route_returns_pairs() -> None:
    rig = Rig()
    async with rig.client() as client:
        within = await client.post(
            URL,
            json={"texts": ["alpha beta", "alpha beta", "zzzz qqqq"], "min_score": 0.9},
            headers=HEADERS,
        )
        cross = await client.post(
            URL,
            json={
                "texts": ["alpha beta", "zzzz qqqq"],
                "against": ["alpha beta"],
                "min_score": 0.9,
            },
            headers=HEADERS,
        )

    assert within.status_code == 200, within.text
    within_body = within.json()
    assert within_body["embedding_model"] == EMBEDDER_MODEL
    assert len(within_body["pairs"]) == 1
    assert within_body["pairs"][0]["a"] == 0
    assert within_body["pairs"][0]["b"] == 1
    assert within_body["pairs"][0]["score"] == pytest.approx(1.0)

    assert cross.status_code == 200, cross.text
    cross_body = cross.json()
    assert cross_body["embedding_model"] == EMBEDDER_MODEL
    assert len(cross_body["pairs"]) == 1
    assert cross_body["pairs"][0]["a"] == 0
    assert cross_body["pairs"][0]["b"] == 0
    assert cross_body["pairs"][0]["score"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("payload", "expected_reason"),
    [
        ({"texts": ["a", "b", "c", "d"], "min_score": 0.5}, "too_many_texts"),
        ({"texts": ["x" * (MAX_TEXT_CHARS + 1), "ok"], "min_score": 0.5}, "text_too_long"),
        ({"texts": ["x" * 20, "y" * 20, "z"], "min_score": 0.5}, "total_too_large"),
        (
            {"texts": ["a", "b"], "min_score": 0.5, "max_pairs": MAX_PAIRS + 1},
            "max_pairs_too_large",
        ),
        ({"texts": ["a", "b"]}, "input_schema_invalid"),
        ({"texts": ["a", "b"], "against": [], "min_score": 0.5}, "input_schema_invalid"),
        ({"texts": [], "min_score": 0.5}, "input_schema_invalid"),
        ({"texts": ["a", "b"], "min_score": 1.5}, "input_schema_invalid"),
    ],
)
async def test_similarity_route_rejects_oversize_request_with_422(
    payload: dict[str, Any], expected_reason: str
) -> None:
    rig = Rig()
    async with rig.client() as client:
        response = await client.post(URL, json=payload, headers=HEADERS)

    assert response.status_code == 422, response.text
    body = response.json()
    assert body["code"] == "validation_error"
    assert body["data"]["reason"] == expected_reason
    assert rig.server.requests == ()


async def test_similarity_route_frozen_namespace_returns_409() -> None:
    rig = Rig()
    async with rig.client() as client:
        # Even an oversize request must fail with 409 namespace_frozen first (no model call).
        response = await client.post(
            FROZEN_URL,
            json={"texts": ["a", "b", "c", "d"], "min_score": 0.5},
            headers=HEADERS,
        )

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "namespace_frozen"
    assert rig.server.requests == ()
    assert rig.metering.events == []


async def test_similarity_route_other_client_app_namespace_returns_404() -> None:
    rig = Rig()
    async with rig.client() as client:
        response = await client.post(
            MISSING_URL,
            json={"texts": ["a", "b"], "min_score": 0.5},
            headers=HEADERS,
        )

    assert response.status_code == 404, response.text
    assert response.json()["code"] == "namespace_not_found"
    assert rig.server.requests == ()
    assert rig.metering.events == []


async def test_similarity_route_model_unavailable_returns_503_with_retry_after() -> None:
    rig = Rig()
    rig.server.script(EMBEDDER_MODEL, HttpError(503), HttpError(503))
    async with rig.client() as client:
        response = await client.post(
            URL,
            json={"texts": ["alpha", "beta"], "min_score": 0.5},
            headers=HEADERS,
        )

    assert response.status_code == 503, response.text
    body = response.json()
    assert body["code"] == "model_unavailable"
    assert int(response.headers["retry-after"]) >= 1


async def test_similarity_route_records_request_usage_and_correlates_uuid_request_id() -> None:
    rig = Rig()
    supplied_id = uuid.uuid4()
    client_text = "private-client-text"
    async with rig.client() as client:
        with capture_logs() as logs:
            uuid_resp = await client.post(
                URL,
                json={"texts": [client_text, "other text"], "min_score": 0.5},
                headers={**HEADERS, "X-Request-Id": str(supplied_id)},
            )
            non_uuid_resp = await client.post(
                URL,
                json={"texts": ["one", "two"], "min_score": 0.5},
                headers={**HEADERS, "X-Request-Id": "not-a-uuid-trace"},
            )

    assert uuid_resp.status_code == 200
    assert non_uuid_resp.status_code == 200
    assert client_text not in repr(logs)
    assert len(rig.metering.events) == 2
    first_source, _ = rig.metering.events[0]
    second_source, _ = rig.metering.events[1]
    assert first_source == RequestUsage(namespace_id=NAMESPACE_ID, request_id=supplied_id)
    assert isinstance(second_source, RequestUsage)
    assert second_source.namespace_id == NAMESPACE_ID
    assert second_source.request_id != supplied_id


async def test_similarity_route_is_rate_limited() -> None:
    limiter = RateLimiter(MemoryCounter(), RateLimitSettings(enabled=True, limit=1, window_s=60))
    rig = Rig(rate_limiter=limiter)
    async with rig.client() as client:
        first = await client.post(
            URL, json={"texts": ["alpha", "beta"], "min_score": 0.5}, headers=HEADERS
        )
        second = await client.post(
            URL, json={"texts": ["alpha", "beta"], "min_score": 0.5}, headers=HEADERS
        )

    assert first.status_code == 200
    assert second.status_code == 429
    assert second.json()["code"] == "rate_limited"
    assert int(second.headers["retry-after"]) >= 1
    assert len(rig.server.requests) == 1
