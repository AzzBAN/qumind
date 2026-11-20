"""``POST /v1/namespaces/{ns}/retrievals`` over the real use case with fake ports (P2B-02b)."""

import datetime as dt
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any, cast

import httpx
import pytest
import structlog

from qumind.api.app import create_app
from qumind.core.config import RetrievalSettings
from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.jobs.errors import CollectionKeysEmpty, CollectionKeysNotFound, ContentNotReady
from qumind.core.jobs.pipeline import PipelineContext
from qumind.core.jobs.registry import PipelineRegistry
from qumind.core.jobs.retrievals import RetrievalOperations
from qumind.core.retrieval.budget import TokenBudget
from qumind.core.retrieval.errors import NoUsableTopics, ScopeTooLarge
from qumind.core.retrieval.schemas import (
    ChunksByIds,
    RetrievalMetadata,
    RetrievalScope,
    RetrievedChunk,
    RetrievedContext,
    ServedChunk,
    StrategyName,
    UsableTopics,
)
from qumind.core.tenancy.errors import NamespaceNotFound
from qumind.core.tenancy.models import NamespaceStatus
from qumind.core.tenancy.schemas import NamespaceRead
from tests.unit.api.conftest import (
    VALID_KEY,
    FakeAuth,
    FakeDocuments,
    FakeJobs,
    FakeNamespaces,
    FakeReads,
    FakeSimilarity,
    make_settings,
)

HEADERS = {"Authorization": f"Bearer {VALID_KEY}"}
URL = "/v1/namespaces/ns/retrievals"
NAMESPACE_ID = uuid.UUID(int=1)
HANDBOOK = uuid.UUID(int=10)
GUIDE = uuid.UUID(int=11)
TOPIC = uuid.UUID(int=100)
MAX_TOKENS = 1000
MAX_KEYS = 3
COLLECTION_IDS = {"handbook": HANDBOOK, "guide": GUIDE}


def _chunk(n: int, collection_id: uuid.UUID = HANDBOOK, tokens: int = 10) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.UUID(int=1000 + n),
        collection_id=collection_id,
        document_id=uuid.UUID(int=2000 + n),
        document_key=f"doc-{n}",
        ordinal=n,
        text=f"text of chunk {n}",
        token_count=tokens,
        heading_trail=("Safety",),
        path_keys=("chapter-1",),
        page_start=None,
        page_end=None,
    )


def _context(
    chunks: Sequence[RetrievedChunk],
    strategy: StrategyName = "full_scope",
    *,
    dropped: tuple[uuid.UUID, ...] = (),
) -> RetrievedContext:
    return RetrievedContext(
        chunks=tuple(chunks),
        metadata=RetrievalMetadata(
            strategy=strategy,
            chunk_count=len(chunks),
            token_count=sum(c.token_count for c in chunks),
            dropped_topic_ids=dropped,
        ),
    )


class FakeRetrieval:
    def __init__(self) -> None:
        self.result = _context([_chunk(1)])
        self.error: Exception | None = None
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def _answer(self, name: str, **kwargs: Any) -> RetrievedContext:
        self.calls.append((name, kwargs))
        if self.error is not None:
            raise self.error
        return self.result

    async def plan(
        self,
        scope: RetrievalScope,
        budget: TokenBudget,
        *,
        recent_topic_ids: Sequence[uuid.UUID] = (),
        max_groups: int | None = None,
    ) -> RetrievedContext:
        return await self._answer(
            "plan",
            scope=scope,
            budget=budget,
            recent_topic_ids=tuple(recent_topic_ids),
            max_groups=max_groups,
        )

    async def full_scope(self, scope: RetrievalScope, budget: TokenBudget) -> RetrievedContext:
        return await self._answer("full_scope", scope=scope, budget=budget)

    async def coverage(
        self,
        scope: RetrievalScope,
        budget: TokenBudget,
        *,
        recent_topic_ids: Sequence[uuid.UUID] = (),
        max_groups: int | None = None,
    ) -> RetrievedContext:
        return await self._answer(
            "coverage",
            scope=scope,
            budget=budget,
            recent_topic_ids=tuple(recent_topic_ids),
            max_groups=max_groups,
        )

    async def targeted(
        self, scope: RetrievalScope, topic_ids: Sequence[uuid.UUID], budget: TokenBudget
    ) -> RetrievedContext:
        return await self._answer(
            "targeted", scope=scope, topic_ids=tuple(topic_ids), budget=budget
        )

    async def usable_topics(
        self, scope: RetrievalScope, topic_ids: Sequence[uuid.UUID]
    ) -> UsableTopics:
        raise AssertionError("the route must not use the submission-time check")


class FakeCollections:
    async def ids_for_keys(self, keys: Sequence[str]) -> tuple[uuid.UUID, ...]:
        if not keys:
            raise CollectionKeysEmpty
        requested = tuple(dict.fromkeys(keys))
        missing = [k for k in requested if k not in COLLECTION_IDS]
        if missing:
            raise CollectionKeysNotFound(missing)
        return tuple(COLLECTION_IDS[k] for k in requested)

    async def ids_by_key(self, keys: Sequence[str]) -> Mapping[str, uuid.UUID]:
        ids = await self.ids_for_keys(keys)
        return dict(zip(dict.fromkeys(keys), ids, strict=True))


class FakeChunks:
    """Serves the chunks the fake retrieval returned, except those marked ``gone``."""

    def __init__(self, retrieval: FakeRetrieval) -> None:
        self._retrieval = retrieval
        self.gone: set[uuid.UUID] = set()  # re-indexed since the retrieval
        self.requests: list[tuple[RetrievalScope, list[uuid.UUID]]] = []

    async def by_ids(self, scope: RetrievalScope, chunk_ids: Sequence[uuid.UUID]) -> ChunksByIds:
        self.requests.append((scope, list(chunk_ids)))
        known = {c.chunk_id: c for c in self._retrieval.result.chunks}
        served = [ServedChunk(known[cid], (TOPIC,)) for cid in chunk_ids if cid not in self.gone]
        return ChunksByIds(
            chunks=tuple(served), missing=tuple(cid for cid in chunk_ids if cid in self.gone)
        )


class FakeStatus:
    async def is_purging(self, namespace_id: uuid.UUID) -> bool:
        return False


class Rig:
    def __init__(self) -> None:
        self.retrieval = FakeRetrieval()
        self.chunks = FakeChunks(self.retrieval)

    def for_prevalidate(self, namespace_id: uuid.UUID) -> PipelineContext:
        return PipelineContext(
            namespace_id=namespace_id,
            job_id=uuid.UUID(int=0),
            gateway=cast(Any, None),
            retrieval=self.retrieval,
            recorder=cast(Any, None),
            logger=structlog.get_logger(),
            namespace_status=FakeStatus(),
            collections=FakeCollections(),
            chunks=self.chunks,
            embedding_model="embedder-v1",
        )


class FakeDatabase:
    @asynccontextmanager
    async def unit_of_work(self, context: RlsContext) -> AsyncIterator[object]:
        yield object()


class FakeNamespaceLookup:
    """``ns`` exists; ``frozen`` is frozen; any other key is missing, purging, or foreign."""

    async def get_by_external_key(
        self, session: object, client_app_id: uuid.UUID, key: str
    ) -> NamespaceRead:
        if key not in {"ns", "frozen"}:
            raise NamespaceNotFound
        return NamespaceRead(
            id=NAMESPACE_ID,
            client_app_id=client_app_id,
            external_key=key,
            status=NamespaceStatus.FROZEN if key == "frozen" else NamespaceStatus.ACTIVE,
            created_at=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
        )


@pytest.fixture
def rig() -> Rig:
    return Rig()


@pytest.fixture
async def client(rig: Rig) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(
        make_settings(max_body=64 * 1024),
        auth=FakeAuth(),
        readiness=[],
        namespaces=FakeNamespaces(),
        documents=FakeDocuments(),
        reads=FakeReads(),
        jobs=FakeJobs(),
        retrievals=RetrievalOperations(
            cast(Database, FakeDatabase()),
            rig,
            RetrievalSettings(max_collection_keys=MAX_KEYS, max_tokens=MAX_TOKENS),
            namespaces=cast(Any, FakeNamespaceLookup()),
        ),
        similarity=FakeSimilarity(),
        pipelines=PipelineRegistry(),
    )
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


async def _post(client: httpx.AsyncClient, body: dict[str, Any], url: str = URL) -> httpx.Response:
    return await client.post(url, json=body, headers=HEADERS)


async def test_retrieval_route_auto_uses_planner(client: httpx.AsyncClient, rig: Rig) -> None:
    rig.retrieval.result = _context([_chunk(1), _chunk(2, tokens=30)], "coverage")

    response = await _post(
        client,
        {
            "collection_keys": ["handbook"],
            "recent_topic_ids": [str(TOPIC)],
            "max_groups": 2,
            "token_budget": 500,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert [name for name, _ in rig.retrieval.calls] == ["plan"]
    _, call = rig.retrieval.calls[0]
    assert call["budget"] == TokenBudget(500)
    assert call["recent_topic_ids"] == (TOPIC,)
    assert call["max_groups"] == 2
    assert call["scope"].namespace_id == NAMESPACE_ID
    assert call["scope"].collection_ids == (HANDBOOK,)
    assert call["scope"].embedding_model == "embedder-v1"
    assert body["strategy_used"] == "coverage"
    assert body["embedding_model"] == "embedder-v1"
    assert body["metadata"] == {
        "dropped_topic_ids": [],
        "uncovered_group_keys": [],
        "total_tokens": 40,
        "budget_tokens": 500,
    }
    assert body["chunks"][0] == {
        "chunk_id": str(uuid.UUID(int=1001)),
        "collection_key": "handbook",
        "document_key": "doc-1",
        "ordinal": 1,
        "heading_trail": ["Safety"],
        "path_keys": ["chapter-1"],
        "token_count": 10,
        "topic_ids": [str(TOPIC)],
    }


async def test_retrieval_route_defaults_to_auto_and_the_configured_maximum_budget(
    client: httpx.AsyncClient, rig: Rig
) -> None:
    response = await _post(client, {"collection_keys": ["handbook"]})

    assert response.status_code == 200
    assert rig.retrieval.calls[0][0] == "plan"
    assert response.json()["metadata"]["budget_tokens"] == MAX_TOKENS


@pytest.mark.parametrize("strategy", ["full_scope", "coverage"])
async def test_retrieval_route_forced_strategies_use_their_own_retriever(
    client: httpx.AsyncClient, rig: Rig, strategy: str
) -> None:
    response = await _post(client, {"collection_keys": ["handbook"], "strategy": strategy})

    assert response.status_code == 200
    assert [name for name, _ in rig.retrieval.calls] == [strategy]


async def test_retrieval_route_maps_collection_keys_back_to_their_chunks(
    client: httpx.AsyncClient, rig: Rig
) -> None:
    rig.retrieval.result = _context([_chunk(1, GUIDE), _chunk(2, HANDBOOK)])

    response = await _post(
        client, {"collection_keys": ["handbook", "guide", "handbook"], "path_prefix": ["a"]}
    )

    assert [c["collection_key"] for c in response.json()["chunks"]] == ["guide", "handbook"]
    scope = rig.retrieval.calls[0][1]["scope"]
    assert scope.collection_ids == (HANDBOOK, GUIDE)
    assert scope.path_prefix == ("a",)


async def test_retrieval_route_targeted_drops_unknown_topics_and_reports_them(
    client: httpx.AsyncClient, rig: Rig
) -> None:
    unknown = uuid.UUID(int=999)
    rig.retrieval.result = _context([_chunk(1)], "targeted", dropped=(unknown,))

    response = await _post(
        client,
        {
            "collection_keys": ["handbook"],
            "strategy": "targeted",
            "topic_ids": [str(TOPIC), str(unknown)],
        },
    )

    assert response.status_code == 200
    assert response.json()["metadata"]["dropped_topic_ids"] == [str(unknown)]
    assert response.json()["strategy_used"] == "targeted"
    assert rig.retrieval.calls[0][1]["topic_ids"] == (TOPIC, unknown)


async def test_retrieval_route_targeted_all_unknown_returns_422_no_usable_topics(
    client: httpx.AsyncClient, rig: Rig
) -> None:
    rig.retrieval.error = NoUsableTopics()

    response = await _post(
        client,
        {"collection_keys": ["handbook"], "strategy": "targeted", "topic_ids": [str(TOPIC)]},
    )

    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"
    assert response.json()["data"] == {"reason": "no_usable_topics"}


async def test_retrieval_route_forced_full_scope_too_large_returns_422(
    client: httpx.AsyncClient, rig: Rig
) -> None:
    rig.retrieval.error = ScopeTooLarge(total_tokens=900, budget_tokens=100)

    response = await _post(
        client, {"collection_keys": ["handbook"], "strategy": "full_scope", "token_budget": 100}
    )

    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"
    assert response.json()["data"] == {
        "reason": "scope_too_large",
        "total_tokens": 900,
        "budget_tokens": 100,
    }


async def test_retrieval_route_text_only_when_include_text(
    client: httpx.AsyncClient, rig: Rig
) -> None:
    without = await _post(client, {"collection_keys": ["handbook"]})
    with_text = await _post(client, {"collection_keys": ["handbook"], "include_text": True})

    assert "text" not in without.json()["chunks"][0]
    assert with_text.json()["chunks"][0]["text"] == "text of chunk 1"


async def test_retrieval_route_token_budget_over_max_returns_422(
    client: httpx.AsyncClient, rig: Rig
) -> None:
    response = await _post(
        client, {"collection_keys": ["handbook"], "token_budget": MAX_TOKENS + 1}
    )

    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"
    assert response.json()["data"] == {
        "reason": "token_budget_too_large",
        "max_token_budget": MAX_TOKENS,
    }
    assert rig.retrieval.calls == []


async def test_retrieval_route_drops_a_chunk_that_was_reindexed_since_retrieval(
    client: httpx.AsyncClient, rig: Rig
) -> None:
    rig.retrieval.result = _context(
        [_chunk(1, tokens=10), _chunk(2, tokens=30), _chunk(3, tokens=5)]
    )
    rig.chunks.gone = {uuid.UUID(int=1002)}

    response = await _post(client, {"collection_keys": ["handbook"]})

    body = response.json()
    assert [c["ordinal"] for c in body["chunks"]] == [1, 3]
    assert body["metadata"]["total_tokens"] == 15
    scope, ids = rig.chunks.requests[0]
    assert ids == [uuid.UUID(int=1001), uuid.UUID(int=1002), uuid.UUID(int=1003)]
    assert scope.collection_ids == (HANDBOOK,)


async def test_retrieval_route_unknown_collection_key_returns_422_with_the_keys(
    client: httpx.AsyncClient, rig: Rig
) -> None:
    response = await _post(client, {"collection_keys": ["handbook", "nope"]})

    assert response.status_code == 422
    assert response.json()["data"] == {
        "reason": "collection_keys_not_found",
        "collection_keys": ["nope"],
    }
    assert rig.retrieval.calls == []


async def test_retrieval_route_content_not_ready_is_409(
    client: httpx.AsyncClient, rig: Rig
) -> None:
    rig.retrieval.error = ContentNotReady()

    response = await _post(client, {"collection_keys": ["handbook"]})

    assert response.status_code == 409
    assert response.json()["code"] == "content_not_ready"


async def test_retrieval_route_too_many_collection_keys_returns_422(
    client: httpx.AsyncClient, rig: Rig
) -> None:
    keys = [f"c{i}" for i in range(MAX_KEYS + 1)]

    response = await _post(client, {"collection_keys": keys})

    assert response.status_code == 422
    assert response.json()["data"] == {
        "reason": "too_many_collection_keys",
        "max_collection_keys": MAX_KEYS,
    }


@pytest.mark.parametrize(
    ("body", "fields"),
    [
        ({"strategy": "auto", "topic_ids": [str(TOPIC)]}, ["topic_ids"]),
        ({"strategy": "full_scope", "recent_topic_ids": [str(TOPIC)]}, ["recent_topic_ids"]),
        ({"strategy": "coverage", "topic_ids": [str(TOPIC)]}, ["topic_ids"]),
        (
            {"strategy": "targeted", "topic_ids": [str(TOPIC)], "max_groups": 2},
            ["max_groups"],
        ),
        (
            {
                "strategy": "full_scope",
                "recent_topic_ids": [str(TOPIC)],
                "max_groups": 1,
            },
            ["recent_topic_ids", "max_groups"],
        ),
    ],
)
async def test_retrieval_route_rejects_fields_the_strategy_does_not_use(
    client: httpx.AsyncClient, rig: Rig, body: dict[str, Any], fields: list[str]
) -> None:
    response = await _post(client, {"collection_keys": ["handbook"], **body})

    assert response.status_code == 422
    assert response.json()["data"] == {"reason": "field_not_allowed", "fields": fields}
    assert rig.retrieval.calls == []


async def test_retrieval_route_targeted_without_topic_ids_returns_422(
    client: httpx.AsyncClient, rig: Rig
) -> None:
    response = await _post(client, {"collection_keys": ["handbook"], "strategy": "targeted"})

    assert response.status_code == 422
    assert response.json()["data"] == {"reason": "topic_ids_required"}


@pytest.mark.parametrize(
    "body",
    [
        {"collection_keys": []},
        {"collection_keys": [""]},
        {"collection_keys": ["handbook"], "token_budget": 0},
        {"collection_keys": ["handbook"], "strategy": "similarity"},
        {"collection_keys": ["handbook"], "max_groups": 0},
        {"collection_keys": ["handbook"], "path_prefix": [""]},
        {"collection_keys": ["handbook"], "topic_ids": ["not-a-uuid"]},
        {"collection_keys": ["handbook"], "topic_ids": [str(TOPIC)] * 101},
        {"collection_keys": ["handbook"], "recent_topic_ids": [str(TOPIC)] * 201},
        {"collection_keys": ["handbook"], "surprise": 1},
        {},
    ],
)
async def test_retrieval_route_malformed_body_returns_422_validation_error(
    client: httpx.AsyncClient, rig: Rig, body: dict[str, Any]
) -> None:
    response = await _post(client, body)

    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"
    assert response.json()["data"]["reason"] == "input_schema_invalid"
    assert response.json()["data"]["errors"]
    assert rig.retrieval.calls == []


async def test_retrieval_route_unparseable_body_returns_400(client: httpx.AsyncClient) -> None:
    response = await client.post(
        URL, content=b"{", headers={**HEADERS, "Content-Type": "application/json"}
    )

    assert response.status_code == 400


async def test_retrieval_route_other_client_app_namespace_returns_404(
    client: httpx.AsyncClient, rig: Rig
) -> None:
    response = await _post(
        client, {"collection_keys": ["handbook"]}, "/v1/namespaces/foreign/retrievals"
    )

    assert response.status_code == 404
    assert response.json()["code"] == "namespace_not_found"
    assert rig.retrieval.calls == []


async def test_retrieval_route_frozen_namespace_allowed(client: httpx.AsyncClient) -> None:
    response = await _post(
        client, {"collection_keys": ["handbook"]}, "/v1/namespaces/frozen/retrievals"
    )

    assert response.status_code == 200


async def test_retrieval_route_requires_an_api_key(client: httpx.AsyncClient) -> None:
    response = await client.post(URL, json={"collection_keys": ["handbook"]})

    assert response.status_code == 401
