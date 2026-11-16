"""Topic listing and collection status routes through the real DB (plan P1-34).

Documents are written through the API, drained from the in-memory queue, and indexed by the
real ``IndexingService`` against the fake model server, so the topics are the real merge output.
"""

import json
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx
import pytest
from sqlalchemy import text

from qumind.core.config import ChunkingSettings, TopicSettings
from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.ingestion.chunker import StructureAwareChunker
from qumind.core.ingestion.reads import MAX_FAILED_DOCUMENTS
from qumind.core.ingestion.service import IndexingService
from qumind.core.ingestion.tasks import INDEX_DOCUMENT_TASK
from qumind.core.jobs.queue import InMemoryTaskQueue
from qumind.core.llm.embedder import Embedder
from qumind.core.metering.service import MeteringService
from qumind.core.topics.service import TopicService
from tests.fakes.file_store import FakeFileStore
from tests.fakes.model_server import FakeModelServer
from tests.integration.api.conftest import SeedApp, SeededApp
from tests.integration.topic_stack import (
    EXTRACTOR_MODEL,
    gateway_for,
    indexing_server,
    role_models,
    topic_extractor,
)

pytestmark = pytest.mark.integration

COLLECTION_URL = "/v1/namespaces/ns/collections/col"
CONTENT = "# Fotosintesis\n\nTumbuhan mengubah cahaya menjadi energi.\n"
WORDS = (
    ("Fotosintesis", "Tumbuhan mengubah cahaya matahari menjadi energi kimia."),
    ("Tektonik lempeng", "Pergerakan lempeng benua di atas mantel bumi."),
    ("Revolusi industri", "Perubahan besar produksi pabrik dan mesin uap."),
    ("Aljabar linear", "Matriks vektor dan transformasi ruang."),
    ("Hukum Newton", "Gaya massa dan percepatan benda bergerak."),
    ("Siklus air", "Penguapan awan hujan dan aliran sungai."),
    ("Demokrasi", "Pemilihan umum dan pembagian kekuasaan negara."),
)


@dataclass(frozen=True, slots=True)
class Indexer:
    service: IndexingService
    server: FakeModelServer
    queue: InMemoryTaskQueue
    db: Database

    async def drain(self) -> None:
        """Run every queued index task, oldest first."""
        while (task := self.queue.take()) is not None:
            if task.name == INDEX_DOCUMENT_TASK:
                await self.service.index_document(
                    uuid.UUID(task.args["namespace_id"]),
                    uuid.UUID(task.args["document_id"]),
                    task.args["expected_hash"],
                )
            self.queue.complete(task)


@pytest.fixture
async def indexer(
    app_db: Database, queue: InMemoryTaskQueue, file_store: FakeFileStore
) -> AsyncIterator[Indexer]:
    server = indexing_server()
    async with server.client(timeout=None) as client:
        gateway = gateway_for(client)
        yield Indexer(
            service=IndexingService(
                db=app_db,
                file_store=file_store,
                embedder=Embedder(gateway, dimensions=1024),
                chunker=StructureAwareChunker(ChunkingSettings(), max_chunks=100),
                recorders=MeteringService(app_db, role_models(), "USD"),
                topic_extractor=topic_extractor(gateway),
                topics=TopicService(TopicSettings()),
            ),
            server=server,
            queue=queue,
            db=app_db,
        )


def _reply(topics: tuple[tuple[str, str], ...]) -> dict[str, object]:
    return {
        "topics": [
            {"label": label, "description": description, "chunk_ordinals": [0]}
            for label, description in topics
        ]
    }


async def _prepare(api: httpx.AsyncClient, seed_app: SeedApp, name: str = "a") -> SeededApp:
    app = await seed_app(name)
    assert (await api.put("/v1/namespaces/ns", headers=app.headers)).status_code == 200
    assert (await api.put(COLLECTION_URL, json={}, headers=app.headers)).status_code == 200
    return app


async def _put(api: httpx.AsyncClient, app: SeededApp, key: str, content: str = CONTENT) -> None:
    response = await api.put(
        f"{COLLECTION_URL}/documents/{key}", json={"content": content}, headers=app.headers
    )
    assert response.status_code == 200


async def _topics(api: httpx.AsyncClient, app: SeededApp, query: str = "") -> httpx.Response:
    return await api.get(f"{COLLECTION_URL}/topics{query}", headers=app.headers)


async def _namespace_id(db: Database, app: SeededApp) -> uuid.UUID:
    async with db.unit_of_work(RlsContext(client_app_id=app.client_app_id)) as s:
        found: uuid.UUID = (await s.execute(text("SELECT id FROM namespace"))).scalar_one()
    return found


async def _topic_id(db: Database, namespace_id: uuid.UUID, label: str) -> uuid.UUID:
    async with db.unit_of_work(RlsContext(namespace_id=namespace_id)) as s:
        found: uuid.UUID = (
            await s.execute(text("SELECT id FROM topic WHERE label = :l"), {"l": label})
        ).scalar_one()
    return found


async def test_topics_endpoint_returns_canonical_ids_only(
    api: httpx.AsyncClient, seed_app: SeedApp, indexer: Indexer, app_db: Database
) -> None:
    app = await _prepare(api, seed_app)
    await _put(api, app, "first")
    await indexer.drain()
    indexer.server.script(EXTRACTOR_MODEL, _reply(WORDS[:3]))
    await _put(api, app, "second", "# Bumi\n\nLempeng bergerak.\n")
    await indexer.drain()
    namespace_id = await _namespace_id(app_db, app)
    absorbed = await _topic_id(app_db, namespace_id, "Tektonik lempeng")
    survivor = await _topic_id(app_db, namespace_id, "Topic A")
    async with app_db.unit_of_work(RlsContext(namespace_id=namespace_id)) as s:
        await TopicService(TopicSettings()).merge_topics(
            s, namespace_id, source_topic_id=absorbed, target_topic_id=survivor
        )

    response = await _topics(api, app)

    assert response.status_code == 200
    items = response.json()["items"]
    ids = [item["id"] for item in items]
    assert str(absorbed) not in ids
    assert str(survivor) in ids
    assert sorted(i["label"] for i in items) == sorted(
        ["Topic A", "Topic B", "Topic C", "Fotosintesis", "Revolusi industri"]
    )
    assert next(i for i in items if i["id"] == str(survivor))["document_count"] == 2
    assert response.json()["next_cursor"] is None


async def test_topics_endpoint_hides_topics_no_document_covers(
    api: httpx.AsyncClient, seed_app: SeedApp, indexer: Indexer
) -> None:
    app = await _prepare(api, seed_app)
    await _put(api, app, "only")
    await indexer.drain()
    assert len((await _topics(api, app)).json()["items"]) == 3

    deleted = await api.delete(f"{COLLECTION_URL}/documents/only", headers=app.headers)

    assert deleted.status_code == 204
    assert (await _topics(api, app)).json() == {"items": [], "next_cursor": None}


async def test_topics_pagination_cursor(
    api: httpx.AsyncClient, seed_app: SeedApp, indexer: Indexer
) -> None:
    app = await _prepare(api, seed_app)
    indexer.server.script(EXTRACTOR_MODEL, _reply(WORDS))
    await _put(api, app, "only")
    await indexer.drain()

    first = (await _topics(api, app, "?limit=3")).json()
    second = (await _topics(api, app, f"?limit=3&cursor={first['next_cursor']}")).json()
    third = (await _topics(api, app, f"?limit=3&cursor={second['next_cursor']}")).json()

    pages = [first, second, third]
    assert [len(p["items"]) for p in pages] == [3, 3, 1]
    assert third["next_cursor"] is None
    labels = [i["label"] for p in pages for i in p["items"]]
    assert sorted(labels) == sorted(label for label, _ in WORDS)
    assert len(set(labels)) == len(WORDS)


async def test_topics_exact_page_has_no_next_cursor(
    api: httpx.AsyncClient, seed_app: SeedApp, indexer: Indexer
) -> None:
    app = await _prepare(api, seed_app)
    await _put(api, app, "only")
    await indexer.drain()

    body = (await _topics(api, app, "?limit=3")).json()

    assert len(body["items"]) == 3
    assert body["next_cursor"] is None


@pytest.mark.parametrize("cursor", ["not-a-cursor", "AAAA", "MjAyNi0xMS0xNyAwMDowMDowMHx4"])
async def test_topics_garbage_cursor_returns_422(
    api: httpx.AsyncClient, seed_app: SeedApp, cursor: str
) -> None:
    app = await _prepare(api, seed_app)

    response = await _topics(api, app, f"?cursor={cursor}")

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_cursor"


async def test_collection_status_counts(
    api: httpx.AsyncClient, seed_app: SeedApp, indexer: Indexer
) -> None:
    app = await _prepare(api, seed_app)
    await _put(api, app, "good")
    await _put(api, app, "blank", "   \n")
    await indexer.drain()
    await _put(api, app, "waiting", "# Baru\n\nBelum diindeks.\n")

    response = await api.get(f"{COLLECTION_URL}/status", headers=app.headers)

    assert response.status_code == 200
    body = response.json()
    last_indexed_at = body.pop("last_indexed_at")
    assert last_indexed_at is not None
    assert body.pop("embedding_model")
    assert body.pop("chunk_count") >= 1
    failed = body.pop("failed_documents")
    assert [f["document_key"] for f in failed] == ["blank"]
    assert failed[0]["code"]
    assert failed[0]["message"]
    assert set(failed[0]) == {"document_key", "code", "message"}
    assert body == {
        "collection": "col",
        "document_count": 3,
        "pending_count": 1,
        "indexed_count": 1,
        "failed_count": 1,
        "topic_count": 3,
        "is_ready": False,
    }


async def test_collection_status_is_ready_when_everything_is_indexed(
    api: httpx.AsyncClient, seed_app: SeedApp, indexer: Indexer
) -> None:
    app = await _prepare(api, seed_app)
    await _put(api, app, "good")
    await indexer.drain()

    body = (await api.get(f"{COLLECTION_URL}/status", headers=app.headers)).json()

    assert body["is_ready"] is True
    assert body["failed_documents"] == []
    assert body["topic_count"] == len((await _topics(api, app)).json()["items"])


async def test_collection_status_caps_failed_documents_but_counts_all(
    api: httpx.AsyncClient, seed_app: SeedApp, indexer: Indexer
) -> None:
    app = await _prepare(api, seed_app)
    total = MAX_FAILED_DOCUMENTS + 3
    for n in range(total):
        await _put(api, app, f"blank-{n:02d}", "   \n")
    await indexer.drain()

    body = (await api.get(f"{COLLECTION_URL}/status", headers=app.headers)).json()

    assert body["failed_count"] == total
    keys = [f["document_key"] for f in body["failed_documents"]]
    assert keys == sorted(keys)
    assert len(keys) == MAX_FAILED_DOCUMENTS


async def test_collection_status_of_empty_collection_is_all_zero(
    api: httpx.AsyncClient, seed_app: SeedApp
) -> None:
    app = await _prepare(api, seed_app)

    response = await api.get(f"{COLLECTION_URL}/status", headers=app.headers)

    assert response.json() == {
        "collection": "col",
        "document_count": 0,
        "pending_count": 0,
        "indexed_count": 0,
        "failed_count": 0,
        "chunk_count": 0,
        "topic_count": 0,
        "embedding_model": None,
        "last_indexed_at": None,
        "is_ready": False,
        "failed_documents": [],
    }


async def test_topic_items_carry_id_label_description_and_document_count(
    api: httpx.AsyncClient, seed_app: SeedApp, indexer: Indexer
) -> None:
    app = await _prepare(api, seed_app)
    await _put(api, app, "only")
    await indexer.drain()

    item = (await _topics(api, app)).json()["items"][0]

    assert set(item) == {"id", "label", "description", "document_count"}
    assert uuid.UUID(item["id"])
    assert item["label"]
    assert item["description"]
    assert item["document_count"] == 1


@pytest.mark.parametrize("path", ["topics", "status"])
async def test_other_client_app_gets_404_for_a_namespace_it_does_not_own(
    api: httpx.AsyncClient, seed_app: SeedApp, indexer: Indexer, path: str
) -> None:
    owner = await _prepare(api, seed_app, "owner")
    await _put(api, owner, "only")
    await indexer.drain()
    intruder = await seed_app("intruder")

    response = await api.get(f"{COLLECTION_URL}/{path}", headers=intruder.headers)

    assert response.status_code == 404
    assert response.json()["code"] == "namespace_not_found"
    assert "Topic" not in json.dumps(response.json())


@pytest.mark.parametrize("path", ["topics", "status"])
async def test_same_namespace_key_in_another_client_app_sees_only_its_own_data(
    api: httpx.AsyncClient, seed_app: SeedApp, indexer: Indexer, path: str
) -> None:
    owner = await _prepare(api, seed_app, "owner")
    await _put(api, owner, "only")
    await indexer.drain()
    other = await _prepare(api, seed_app, "other")

    response = await api.get(f"{COLLECTION_URL}/{path}", headers=other.headers)

    assert response.status_code == 200
    body = response.json()
    assert body.get("items", []) == []
    assert body.get("document_count", 0) == 0


@pytest.mark.parametrize("path", ["topics", "status"])
async def test_unknown_collection_returns_404(
    api: httpx.AsyncClient, seed_app: SeedApp, path: str
) -> None:
    app = await _prepare(api, seed_app)

    response = await api.get(f"/v1/namespaces/ns/collections/nope/{path}", headers=app.headers)

    assert response.status_code == 404
    assert response.json()["code"] == "collection_not_found"


async def test_reads_are_allowed_on_a_frozen_namespace(
    api: httpx.AsyncClient, seed_app: SeedApp
) -> None:
    app = await _prepare(api, seed_app)
    assert (await api.post("/v1/namespaces/ns/freeze", headers=app.headers)).status_code == 200

    topics = await _topics(api, app)
    status = await api.get(f"{COLLECTION_URL}/status", headers=app.headers)

    assert (topics.status_code, status.status_code) == (200, 200)
