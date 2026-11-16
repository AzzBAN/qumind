"""ChunkRepo against real Postgres + pgvector, as the non-owner app role (plan P1-26, B17)."""

import math
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any

import httpx
import pytest
from sqlalchemy import event, text
from sqlalchemy.exc import DBAPIError, IntegrityError, InvalidRequestError
from sqlalchemy.ext.asyncio import AsyncEngine

from qumind.core.config import DEFAULT_EMBEDDING_DIMENSIONS, ModelRetrySettings, ModelRole
from qumind.core.config import ModelRoleSettings as RoleSettings
from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.documents.errors import NonFiniteEmbedding
from qumind.core.documents.models import EMBEDDING_DIMENSIONS
from qumind.core.documents.repo import ChunkRepo, CollectionRepo, DocumentRepo
from qumind.core.documents.schemas import NewChunk
from qumind.core.llm.embedder import Embedder
from qumind.core.llm.errors import EmbeddingDimensionMismatch
from qumind.core.llm.gateway import ModelGateway
from qumind.core.usage_types import ModelCallUsage
from tests.fakes.embedder import FakeEmbedder
from tests.fakes.model_server import DEFAULT_BASE_URL, DEFAULT_ROLE_MODELS, FakeModelServer
from tests.integration.conftest import DbUrls
from tests.integration.seeding import owner_engine, seed_client_app, seed_namespace

pytestmark = pytest.mark.integration

MODEL = "qwen3-embedding-0.6b"
FLOAT32_TOLERANCE = 1e-6
EMBEDDER = FakeEmbedder(EMBEDDING_DIMENSIONS)
TEXTS = (
    "Fotosintesis mengubah energi cahaya menjadi energi kimia.",
    "Klorofil menyerap cahaya merah dan biru.",
    "Stomata mengatur pertukaran gas pada daun.",
    "Akar menyerap air dan mineral dari tanah.",
    "Photosynthesis releases oxygen as a by-product.",
)
COLLECTIONS = CollectionRepo()
DOCUMENTS = DocumentRepo()
CHUNKS = ChunkRepo()


@dataclass(frozen=True, slots=True)
class Doc:
    namespace_id: uuid.UUID
    collection_id: uuid.UUID
    document_id: uuid.UUID


@dataclass(frozen=True, slots=True)
class World:
    ns_a: uuid.UUID
    ns_b: uuid.UUID


@pytest.fixture
async def world(migrated_db: DbUrls) -> World:
    async with owner_engine(migrated_db) as eng:
        app = await seed_client_app(eng, "a")
        return World(
            ns_a=await seed_namespace(eng, app, "a"), ns_b=await seed_namespace(eng, app, "b")
        )


def ctx(ns: uuid.UUID) -> RlsContext:
    return RlsContext(namespace_id=ns)


async def make_document(app_db: Database, ns: uuid.UUID, key: str = "doc") -> Doc:
    async with app_db.unit_of_work(ctx(ns)) as session:
        collection = await COLLECTIONS.upsert(session, ns, "col", title=None, metadata=None)
        document = await DOCUMENTS.insert_if_absent(
            session,
            ns,
            collection.id,
            key,
            path=[],
            title=None,
            metadata={},
            content_hash="h1",
            source_updated_at=None,
        )
        assert document is not None
        return Doc(ns, collection.id, document.id)


def new_chunks(texts: Sequence[str] = TEXTS, *, dimensions: int | None = None) -> list[NewChunk]:
    embedder = EMBEDDER if dimensions is None else FakeEmbedder(dimensions)
    return [
        NewChunk(
            ordinal=i,
            text=t,
            token_count=len(t.split()),
            heading_trail=("Bab 1", f"Bagian {i}"),
            document_path=("biologi", "fotosintesis"),
            page_start=i + 1 if i % 2 else None,
            page_end=i + 2 if i % 2 else None,
            embedding=tuple(embedder.embed(t)),
        )
        for i, t in enumerate(texts)
    ]


async def insert(
    app_db: Database,
    doc: Doc,
    content_hash: str,
    chunks: Sequence[NewChunk] | None = None,
    *,
    repo: ChunkRepo = CHUNKS,
    model: str = MODEL,
) -> list[uuid.UUID]:
    async with app_db.unit_of_work(ctx(doc.namespace_id)) as session:
        return await repo.insert_version(
            session,
            doc.namespace_id,
            collection_id=doc.collection_id,
            document_id=doc.document_id,
            content_hash=content_hash,
            embedding_model=model,
            chunks=new_chunks() if chunks is None else chunks,
        )


async def version(app_db: Database, doc: Doc, content_hash: str) -> list[int]:
    async with app_db.unit_of_work(ctx(doc.namespace_id)) as session:
        rows = await CHUNKS.list_version(session, doc.namespace_id, doc.document_id, content_hash)
    return [r.ordinal for r in rows]


@dataclass
class StatementLog:
    inserts: list[tuple[str, bool]] = field(default_factory=list)


@contextmanager
def capture_chunk_inserts(engine: AsyncEngine) -> Iterator[StatementLog]:
    log = StatementLog()

    def before(
        _conn: Any, _cursor: Any, statement: str, _params: Any, _ctx: Any, executemany: bool
    ) -> None:
        if statement.lstrip().upper().startswith("INSERT INTO CHUNK"):
            log.inserts.append((statement, executemany))

    event.listen(engine.sync_engine, "before_cursor_execute", before)
    try:
        yield log
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", before)


# --- insert ---------------------------------------------------------------------------


async def test_embedding_model_stored_on_every_row(app_db: Database, world: World) -> None:
    doc = await make_document(app_db, world.ns_a)

    await insert(app_db, doc, "h1", repo=ChunkRepo(insert_batch_size=2))

    async with app_db.unit_of_work(ctx(world.ns_a)) as session:
        models = (
            (await session.execute(text("SELECT embedding_model FROM chunk ORDER BY ordinal")))
            .scalars()
            .all()
        )
    assert models == [MODEL] * len(TEXTS)


async def test_bulk_insert_single_statement_per_batch(app_db: Database, world: World) -> None:
    doc = await make_document(app_db, world.ns_a)
    repo = ChunkRepo(insert_batch_size=2)

    with capture_chunk_inserts(app_db.engine) as log:
        await insert(app_db, doc, "h1", repo=repo)

    assert len(log.inserts) == math.ceil(len(TEXTS) / 2)
    assert not any(executemany for _, executemany in log.inserts)
    assert await version(app_db, doc, "h1") == list(range(len(TEXTS)))


async def test_bulk_insert_of_no_chunks_executes_nothing(app_db: Database, world: World) -> None:
    doc = await make_document(app_db, world.ns_a)

    with capture_chunk_inserts(app_db.engine) as log:
        ids = await insert(app_db, doc, "h1", [])

    assert ids == []
    assert log.inserts == []


async def test_insert_returns_ids_in_input_order(app_db: Database, world: World) -> None:
    doc = await make_document(app_db, world.ns_a)

    ids = await insert(app_db, doc, "h1")

    async with app_db.unit_of_work(ctx(world.ns_a)) as session:
        rows = await CHUNKS.list_version(session, world.ns_a, doc.document_id, "h1")
    assert [r.id for r in rows] == ids


async def test_insert_round_trips_fields_and_vector_values(app_db: Database, world: World) -> None:
    doc = await make_document(app_db, world.ns_a)
    chunks = new_chunks()

    await insert(app_db, doc, "h1", chunks)

    async with app_db.unit_of_work(ctx(world.ns_a)) as session:
        rows = await CHUNKS.list_version(session, world.ns_a, doc.document_id, "h1")
        stored = (
            (await session.execute(text("SELECT embedding::text FROM chunk ORDER BY ordinal")))
            .scalars()
            .all()
        )
    for row, chunk in zip(rows, chunks, strict=True):
        assert (row.namespace_id, row.collection_id, row.document_id) == (
            doc.namespace_id,
            doc.collection_id,
            doc.document_id,
        )
        assert (row.ordinal, row.text, row.token_count) == (
            chunk.ordinal,
            chunk.text,
            chunk.token_count,
        )
        assert row.heading_trail == list(chunk.heading_trail)
        assert row.document_path == list(chunk.document_path)
        assert (row.page_start, row.page_end) == (chunk.page_start, chunk.page_end)
        assert row.content_hash == "h1"
    for literal, chunk in zip(stored, chunks, strict=True):
        values = [float(v) for v in literal.strip("[]").split(",")]
        assert values == pytest.approx(list(chunk.embedding), abs=FLOAT32_TOLERANCE)


async def test_stored_vector_is_searchable_by_cosine_distance(
    app_db: Database, world: World
) -> None:
    doc = await make_document(app_db, world.ns_a)
    await insert(app_db, doc, "h1")
    query = "[" + ",".join(repr(v) for v in EMBEDDER.embed(TEXTS[2])) + "]"

    async with app_db.unit_of_work(ctx(world.ns_a)) as session:
        nearest = (
            await session.execute(
                text(
                    "SELECT ordinal FROM chunk WHERE namespace_id = :ns "
                    "ORDER BY embedding <=> CAST(:q AS vector) LIMIT 1"
                ),
                {"ns": world.ns_a, "q": query},
            )
        ).scalar_one()
    assert nearest == 2


async def test_list_version_does_not_load_embeddings(app_db: Database, world: World) -> None:
    doc = await make_document(app_db, world.ns_a)
    await insert(app_db, doc, "h1")

    async with app_db.unit_of_work(ctx(world.ns_a)) as session:
        rows = await CHUNKS.list_version(session, world.ns_a, doc.document_id, "h1")
        # Inside the session: raiseload refuses the lazy load instead of issuing a query.
        with pytest.raises(InvalidRequestError, match=r"embedding.*raiseload"):
            _ = rows[0].embedding


async def test_insert_rejects_vectors_of_the_wrong_dimension(
    app_db: Database, world: World
) -> None:
    doc = await make_document(app_db, world.ns_a)

    with pytest.raises(EmbeddingDimensionMismatch):
        await insert(app_db, doc, "h1", new_chunks(dimensions=EMBEDDING_DIMENSIONS // 2))

    assert await version(app_db, doc, "h1") == []


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf], ids=["nan", "inf", "neg_inf"])
async def test_insert_rejects_non_finite_vectors_and_writes_no_rows(
    app_db: Database, world: World, bad: float
) -> None:
    doc = await make_document(app_db, world.ns_a)
    chunks = new_chunks()
    poisoned = list(chunks[-1].embedding)
    poisoned[3] = bad
    chunks[-1] = replace(chunks[-1], embedding=tuple(poisoned))

    with pytest.raises(NonFiniteEmbedding) as excinfo:
        await insert(app_db, doc, "h1", chunks)

    assert excinfo.value.code == "embedding_not_finite"
    assert "nan" not in str(excinfo.value).lower()
    assert await version(app_db, doc, "h1") == []


async def test_insert_rejects_duplicate_ordinal_in_one_version(
    app_db: Database, world: World
) -> None:
    doc = await make_document(app_db, world.ns_a)
    await insert(app_db, doc, "h1")

    with pytest.raises(IntegrityError):
        await insert(app_db, doc, "h1")


async def test_two_versions_of_one_document_coexist(app_db: Database, world: World) -> None:
    doc = await make_document(app_db, world.ns_a)

    await insert(app_db, doc, "h1")
    await insert(app_db, doc, "h2", new_chunks(TEXTS[:2]))

    assert await version(app_db, doc, "h1") == list(range(len(TEXTS)))
    assert await version(app_db, doc, "h2") == [0, 1]


# --- swap primitives (B17) ------------------------------------------------------------


async def test_delete_other_versions_keeps_only_the_given_hash(
    app_db: Database, world: World
) -> None:
    doc = await make_document(app_db, world.ns_a)
    other = await make_document(app_db, world.ns_a, "other")
    await insert(app_db, doc, "h1")
    await insert(app_db, doc, "h2", new_chunks(TEXTS[:2]))
    await insert(app_db, doc, "h3", new_chunks(TEXTS[:1]))
    await insert(app_db, other, "h1")

    async with app_db.unit_of_work(ctx(world.ns_a)) as session:
        deleted = await CHUNKS.delete_other_versions(
            session, world.ns_a, doc.document_id, keep_content_hash="h2"
        )

    assert deleted == len(TEXTS) + 1
    assert await version(app_db, doc, "h1") == []
    assert await version(app_db, doc, "h2") == [0, 1]
    assert await version(app_db, doc, "h3") == []
    assert await version(app_db, other, "h1") == list(range(len(TEXTS)))


async def test_delete_version_removes_only_that_set(app_db: Database, world: World) -> None:
    doc = await make_document(app_db, world.ns_a)
    other = await make_document(app_db, world.ns_a, "other")
    await insert(app_db, doc, "h1")
    await insert(app_db, doc, "h2", new_chunks(TEXTS[:2]))
    await insert(app_db, other, "h2")

    async with app_db.unit_of_work(ctx(world.ns_a)) as session:
        deleted = await CHUNKS.delete_version(session, world.ns_a, doc.document_id, "h2")

    assert deleted == 2
    assert await version(app_db, doc, "h1") == list(range(len(TEXTS)))
    assert await version(app_db, doc, "h2") == []
    assert await version(app_db, other, "h2") == list(range(len(TEXTS)))


async def test_delete_version_of_missing_set_is_a_noop(app_db: Database, world: World) -> None:
    doc = await make_document(app_db, world.ns_a)

    async with app_db.unit_of_work(ctx(world.ns_a)) as session:
        deleted = await CHUNKS.delete_version(session, world.ns_a, doc.document_id, "nope")

    assert deleted == 0


# --- namespace isolation --------------------------------------------------------------


async def test_chunk_repo_cannot_read_another_namespaces_chunks(
    app_db: Database, world: World
) -> None:
    doc = await make_document(app_db, world.ns_a)
    await insert(app_db, doc, "h1")

    # RLS context of B, B's id: RLS and the repo filter both exclude A's rows.
    async with app_db.unit_of_work(ctx(world.ns_b)) as session:
        under_b = await CHUNKS.list_version(session, world.ns_b, doc.document_id, "h1")
    # RLS context of A, B's id: the explicit namespace filter alone excludes them.
    async with app_db.unit_of_work(ctx(world.ns_a)) as session:
        filtered = await CHUNKS.list_version(session, world.ns_b, doc.document_id, "h1")

    assert (under_b, filtered) == ([], [])
    assert await version(app_db, doc, "h1") == list(range(len(TEXTS)))


async def test_chunk_repo_cannot_write_into_another_namespaces_document(
    app_db: Database, world: World
) -> None:
    doc_a = await make_document(app_db, world.ns_a)
    in_b = Doc(world.ns_b, doc_a.collection_id, doc_a.document_id)

    # B's own namespace id pointing at A's document: the composite FK refuses it.
    with pytest.raises(IntegrityError):
        await insert(app_db, in_b, "h1")
    # A's namespace id under B's RLS context: the policy refuses it.
    with pytest.raises(DBAPIError, match="row-level security"):
        async with app_db.unit_of_work(ctx(world.ns_b)) as session:
            await CHUNKS.insert_version(
                session,
                world.ns_a,
                collection_id=doc_a.collection_id,
                document_id=doc_a.document_id,
                content_hash="h1",
                embedding_model=MODEL,
                chunks=new_chunks(),
            )

    assert await version(app_db, doc_a, "h1") == []


async def test_chunk_repo_cannot_delete_another_namespaces_chunks(
    app_db: Database, world: World
) -> None:
    doc = await make_document(app_db, world.ns_a)
    await insert(app_db, doc, "h1")

    async with app_db.unit_of_work(ctx(world.ns_b)) as session:
        by_version = await CHUNKS.delete_version(session, world.ns_b, doc.document_id, "h1")
        by_others = await CHUNKS.delete_other_versions(
            session, world.ns_b, doc.document_id, keep_content_hash="x"
        )
    async with app_db.unit_of_work(ctx(world.ns_a)) as session:
        filtered = await CHUNKS.delete_version(session, world.ns_b, doc.document_id, "h1")
        filtered_others = await CHUNKS.delete_other_versions(
            session, world.ns_b, doc.document_id, keep_content_hash="x"
        )

    assert (by_version, by_others, filtered, filtered_others) == (0, 0, 0, 0)
    assert await version(app_db, doc, "h1") == list(range(len(TEXTS)))


# --- startup dimension check (B3) -----------------------------------------------------


async def test_embedding_column_dimensions_read_from_catalog(
    app_db: Database, world: World
) -> None:
    async with app_db.unit_of_work(ctx(world.ns_a)) as session:
        dimensions = await CHUNKS.embedding_column_dimensions(session)

    assert dimensions == EMBEDDING_DIMENSIONS == DEFAULT_EMBEDDING_DIMENSIONS


@dataclass
class _Recorder:
    events: list[ModelCallUsage] = field(default_factory=list)

    async def record(self, usage: ModelCallUsage) -> None:
        self.events.append(usage)


async def test_startup_check_passes_when_database_config_and_model_agree(
    app_db: Database, world: World
) -> None:
    server = FakeModelServer.with_default_models()
    model = DEFAULT_ROLE_MODELS[ModelRole.EMBEDDER]
    recorder = _Recorder()
    async with app_db.unit_of_work(ctx(world.ns_a)) as session:
        column = await CHUNKS.embedding_column_dimensions(session)

    client: httpx.AsyncClient
    async with server.client(timeout=None) as client:
        gateway = ModelGateway(
            models={ModelRole.EMBEDDER: RoleSettings(base_url=DEFAULT_BASE_URL, model=model)},
            retry=ModelRetrySettings(),
            client=client,
        )
        embedder = Embedder(gateway, dimensions=DEFAULT_EMBEDDING_DIMENSIONS)
        await embedder.verify_dimensions(column_dimensions=column, recorder=recorder)

    assert len(recorder.events) == 1
