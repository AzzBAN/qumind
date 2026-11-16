"""Topic listing and collection status route boundary behavior with a fake read layer (P1-34)."""

import uuid
from datetime import UTC, datetime

import pytest

from qumind.core.ingestion.reads import CollectionStatusRead
from qumind.core.topics.listing import TopicSummary
from tests.unit.api.conftest import VALID_KEY, ClientFactory, FakeReads

HEADERS = {"Authorization": f"Bearer {VALID_KEY}"}
BASE = "/v1/namespaces/ns/collections/col"
T0 = datetime(2026, 11, 17, tzinfo=UTC)


def _reads(make_client: ClientFactory) -> FakeReads:
    reads: FakeReads = make_client.app.state.reads  # type: ignore[attr-defined]
    return reads


def _topic(n: int) -> TopicSummary:
    return TopicSummary(uuid.UUID(int=n), f"Topic {n}", f"About {n}.", n, T0)


async def test_list_topics_maps_page_and_next_cursor(make_client: ClientFactory) -> None:
    client = make_client()
    _reads(make_client).topics = [_topic(1), _topic(2), _topic(3)]

    response = await client.get(f"{BASE}/topics?limit=2", headers=HEADERS)

    assert response.status_code == 200
    body = response.json()
    assert [t["label"] for t in body["items"]] == ["Topic 1", "Topic 2"]
    assert body["items"][0] == {
        "id": str(uuid.UUID(int=1)),
        "label": "Topic 1",
        "description": "About 1.",
        "document_count": 1,
    }
    assert body["next_cursor"] == "2"


async def test_list_topics_passes_cursor_and_default_limit(make_client: ClientFactory) -> None:
    client = make_client()
    reads = _reads(make_client)
    reads.topics = [_topic(1), _topic(2), _topic(3)]

    response = await client.get(f"{BASE}/topics?cursor=2", headers=HEADERS)

    assert [t["label"] for t in response.json()["items"]] == ["Topic 3"]
    assert response.json()["next_cursor"] is None
    assert reads.calls == [("list_topics", ("ns", "col", "2", 50))]


@pytest.mark.parametrize("limit", ["0", "101", "-1", "abc"])
async def test_list_topics_rejects_limit_outside_1_to_100(
    make_client: ClientFactory, limit: str
) -> None:
    client = make_client()

    response = await client.get(f"{BASE}/topics?limit={limit}", headers=HEADERS)

    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"
    assert _reads(make_client).calls == []


async def test_list_topics_limit_100_is_accepted(make_client: ClientFactory) -> None:
    client = make_client()

    response = await client.get(f"{BASE}/topics?limit=100", headers=HEADERS)

    assert response.status_code == 200


async def test_list_topics_invalid_cursor_returns_422(make_client: ClientFactory) -> None:
    client = make_client()

    response = await client.get(f"{BASE}/topics?cursor=bad", headers=HEADERS)

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_cursor"


async def test_list_topics_unknown_collection_returns_404(make_client: ClientFactory) -> None:
    client = make_client()
    _reads(make_client).missing = True

    response = await client.get(f"{BASE}/topics", headers=HEADERS)

    assert response.status_code == 404
    assert response.json()["code"] == "collection_not_found"


@pytest.mark.parametrize("path", ["topics", "status"])
async def test_routes_require_a_valid_api_key(make_client: ClientFactory, path: str) -> None:
    client = make_client()

    response = await client.get(f"{BASE}/{path}")

    assert response.status_code == 401
    assert response.json()["code"] == "invalid_api_key"


async def test_status_maps_counts_and_serving_details(make_client: ClientFactory) -> None:
    client = make_client()

    response = await client.get(f"{BASE}/status", headers=HEADERS)

    assert response.status_code == 200
    assert response.json() == {
        "collection": "col",
        "document_count": 6,
        "pending_count": 2,
        "indexed_count": 3,
        "failed_count": 1,
        "chunk_count": 40,
        "topic_count": 5,
        "embedding_model": "embed-v1",
        "last_indexed_at": "2026-11-17T08:30:00Z",
        "is_ready": False,
        "failed_documents": [
            {"document_key": "bad-doc", "code": "empty_file", "message": "The file has no text"}
        ],
    }


@pytest.mark.parametrize(
    ("pending", "indexed", "failed", "ready"),
    [(0, 3, 0, True), (1, 3, 0, False), (0, 3, 1, False), (0, 0, 0, False)],
)
async def test_status_is_ready_only_when_indexed_and_nothing_pending_or_failed(
    make_client: ClientFactory, pending: int, indexed: int, failed: int, ready: bool
) -> None:
    client = make_client()
    _reads(make_client).status = CollectionStatusRead(
        document_count=pending + indexed + failed,
        pending_count=pending,
        indexed_count=indexed,
        failed_count=failed,
    )

    body = (await client.get(f"{BASE}/status", headers=HEADERS)).json()

    assert body["is_ready"] is ready
    assert body["failed_documents"] == []
    assert body["embedding_model"] is None
    assert body["last_indexed_at"] is None


async def test_status_unknown_collection_returns_404(make_client: ClientFactory) -> None:
    client = make_client()
    _reads(make_client).missing = True

    response = await client.get(f"{BASE}/status", headers=HEADERS)

    assert response.status_code == 404
    assert response.json()["code"] == "collection_not_found"
