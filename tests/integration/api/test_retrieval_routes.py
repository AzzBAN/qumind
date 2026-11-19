"""``POST /v1/namespaces/{ns}/retrievals`` against a real database (P2B-02b).

The app runs as the non-owner role (RLS applies). Content is seeded straight into the tables
with the retrieval rig, using the active embedding model of the app under test.
"""

import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx
import pytest

from qumind.core.db.session import Database
from qumind.core.ingestion.commands import DocumentCommands
from qumind.core.jobs.queue import InMemoryTaskQueue
from tests.integration.api.conftest import SeedApp, SeededApp, build_app
from tests.integration.retrieval.rig import MODEL, make_collection, make_document, segment
from tests.integration.retrieval.topic_rig import make_topic
from tests.integration.seeding import owner_engine, seed_namespace, set_namespace_status
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration

URL = "/v1/namespaces/ns/retrievals"
TEXTS = ["alpha beta gamma", "delta epsilon"]


@dataclass(frozen=True, slots=True)
class World:
    app: SeededApp
    namespace_id: uuid.UUID
    collection_id: uuid.UUID
    chunk_ids: tuple[uuid.UUID, ...]
    topic_id: uuid.UUID


@pytest.fixture
async def api(
    app_db: Database, commands: DocumentCommands, queue: InMemoryTaskQueue
) -> AsyncIterator[httpx.AsyncClient]:
    app = build_app(app_db, commands, queue, embedding_model=MODEL)
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest.fixture
async def world(app_db: Database, seed_app: SeedApp, migrated_db: DbUrls) -> World:
    app = await seed_app("owner")
    async with owner_engine(migrated_db) as eng:
        ns = await seed_namespace(eng, app.client_app_id, "ns")
    col = await make_collection(app_db, ns, "handbook")
    doc = await make_document(app_db, ns, col, "doc-1", TEXTS, path=[segment("chapter-1", 0)])
    topic = await make_topic(app_db, ns, col, "greek", {doc.chunk_ids[0]: 1.0})
    return World(app, ns, col, doc.chunk_ids, topic)


async def _post(
    api: httpx.AsyncClient, world: World, body: dict[str, Any], url: str = URL
) -> httpx.Response:
    return await api.post(url, json=body, headers=world.app.headers)


async def test_retrieval_route_auto_uses_planner(api: httpx.AsyncClient, world: World) -> None:
    response = await _post(api, world, {"collection_keys": ["handbook"], "include_text": True})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["strategy_used"] == "full_scope"  # the scope fits the default budget
    assert body["embedding_model"] == MODEL
    chunks = {c["chunk_id"]: c for c in body["chunks"]}
    assert set(chunks) == {str(c) for c in world.chunk_ids}
    first = chunks[str(world.chunk_ids[0])]
    assert first["collection_key"] == "handbook"
    assert first["document_key"] == "doc-1"
    assert first["path_keys"] == ["chapter-1"]
    assert first["topic_ids"] == [str(world.topic_id)]
    assert first["text"] == TEXTS[0]
    assert chunks[str(world.chunk_ids[1])]["topic_ids"] == []
    assert body["metadata"]["total_tokens"] == sum(len(t.split()) for t in TEXTS)


async def test_retrieval_route_auto_falls_back_to_coverage_when_the_scope_is_too_big(
    api: httpx.AsyncClient, world: World
) -> None:
    response = await _post(api, world, {"collection_keys": ["handbook"], "token_budget": 3})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["strategy_used"] == "coverage"
    assert body["metadata"]["total_tokens"] <= 3


async def test_retrieval_route_text_only_when_include_text(
    api: httpx.AsyncClient, world: World
) -> None:
    response = await _post(api, world, {"collection_keys": ["handbook"]})

    assert all("text" not in chunk for chunk in response.json()["chunks"])


async def test_retrieval_route_targeted_drops_unknown_topics_and_reports_them(
    api: httpx.AsyncClient, world: World
) -> None:
    unknown = str(uuid.uuid4())

    response = await _post(
        api,
        world,
        {
            "collection_keys": ["handbook"],
            "strategy": "targeted",
            "topic_ids": [str(world.topic_id), unknown],
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["strategy_used"] == "targeted"
    assert body["metadata"]["dropped_topic_ids"] == [unknown]
    assert [c["chunk_id"] for c in body["chunks"]] == [str(world.chunk_ids[0])]


async def test_retrieval_route_targeted_all_unknown_returns_422_no_usable_topics(
    api: httpx.AsyncClient, world: World
) -> None:
    response = await _post(
        api,
        world,
        {
            "collection_keys": ["handbook"],
            "strategy": "targeted",
            "topic_ids": [str(uuid.uuid4())],
        },
    )

    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"
    assert response.json()["data"] == {"reason": "no_usable_topics"}


async def test_retrieval_route_forced_full_scope_too_large_returns_422(
    api: httpx.AsyncClient, world: World
) -> None:
    response = await _post(
        api,
        world,
        {"collection_keys": ["handbook"], "strategy": "full_scope", "token_budget": 3},
    )

    assert response.status_code == 422
    assert response.json()["data"] == {
        "reason": "scope_too_large",
        "total_tokens": 5,
        "budget_tokens": 3,
    }


async def test_retrieval_route_token_budget_over_max_returns_422(
    api: httpx.AsyncClient, world: World
) -> None:
    response = await _post(api, world, {"collection_keys": ["handbook"], "token_budget": 32001})

    assert response.status_code == 422
    assert response.json()["data"]["reason"] == "token_budget_too_large"


async def test_retrieval_route_unknown_collection_returns_422_collection_keys_not_found(
    api: httpx.AsyncClient, world: World
) -> None:
    response = await _post(api, world, {"collection_keys": ["handbook", "nope"]})

    assert response.status_code == 422
    assert response.json()["data"] == {
        "reason": "collection_keys_not_found",
        "collection_keys": ["nope"],
    }


async def test_retrieval_route_unindexed_collection_returns_409_content_not_ready(
    api: httpx.AsyncClient, app_db: Database, world: World
) -> None:
    empty = await make_collection(app_db, world.namespace_id, "unindexed")
    await make_document(app_db, world.namespace_id, empty, "d", ["pending text"], indexed=False)

    plain = await _post(api, world, {"collection_keys": ["unindexed"]})
    # Readiness is checked first: unknown topics must not turn this into a 422.
    targeted = await _post(
        api,
        world,
        {
            "collection_keys": ["unindexed"],
            "strategy": "targeted",
            "topic_ids": [str(uuid.uuid4())],
        },
    )

    for response in (plain, targeted):
        assert response.status_code == 409, response.text
        assert response.json()["code"] == "content_not_ready"


async def test_retrieval_route_other_client_app_namespace_returns_404(
    api: httpx.AsyncClient, world: World, seed_app: SeedApp
) -> None:
    other = await seed_app("other")

    response = await api.post(URL, json={"collection_keys": ["handbook"]}, headers=other.headers)

    assert response.status_code == 404
    assert response.json()["code"] == "namespace_not_found"


async def test_retrieval_route_missing_namespace_returns_404(
    api: httpx.AsyncClient, world: World
) -> None:
    response = await _post(
        api, world, {"collection_keys": ["handbook"]}, "/v1/namespaces/absent/retrievals"
    )

    assert response.status_code == 404


async def test_retrieval_route_frozen_namespace_allowed(
    api: httpx.AsyncClient, world: World, migrated_db: DbUrls
) -> None:
    async with owner_engine(migrated_db) as eng:
        await set_namespace_status(eng, world.app.client_app_id, world.namespace_id, "frozen")

    response = await _post(api, world, {"collection_keys": ["handbook"]})

    assert response.status_code == 200, response.text
    assert len(response.json()["chunks"]) == len(TEXTS)


async def test_retrieval_route_purging_namespace_returns_404(
    api: httpx.AsyncClient, world: World, migrated_db: DbUrls
) -> None:
    async with owner_engine(migrated_db) as eng:
        await set_namespace_status(eng, world.app.client_app_id, world.namespace_id, "purging")

    response = await _post(api, world, {"collection_keys": ["handbook"]})

    assert response.status_code == 404
    assert response.json()["code"] == "namespace_not_found"


async def test_retrieval_route_never_returns_another_namespaces_chunks_or_topics(
    api: httpx.AsyncClient, app_db: Database, world: World, migrated_db: DbUrls
) -> None:
    async with owner_engine(migrated_db) as eng:
        foreign_ns = await seed_namespace(eng, world.app.client_app_id, "other-ns")
    foreign_col = await make_collection(app_db, foreign_ns, "handbook")
    foreign = await make_document(app_db, foreign_ns, foreign_col, "secret", ["private words"])
    foreign_topic = await make_topic(
        app_db, foreign_ns, foreign_col, "secret topic", {foreign.chunk_ids[0]: 1.0}
    )

    plain = await _post(api, world, {"collection_keys": ["handbook"], "include_text": True})
    targeted = await _post(
        api,
        world,
        {
            "collection_keys": ["handbook"],
            "strategy": "targeted",
            "topic_ids": [str(foreign_topic)],
        },
    )

    assert "private words" not in plain.text
    assert str(foreign.chunk_ids[0]) not in plain.text
    assert targeted.status_code == 422
    assert targeted.json()["data"] == {"reason": "no_usable_topics"}
