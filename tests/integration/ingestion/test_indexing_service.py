"""Indexing orchestrator against real Postgres, as the non-owner app role (plan P1-27)."""

import asyncio
import math
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field

import pytest
from pydantic import SecretStr
from sqlalchemy import text

from qumind.core.config import (
    ChunkingSettings,
    FetchSettings,
    ModelRole,
    TopicSettings,
)
from qumind.core.db.engine import create_engine
from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.documents.deletion import DocumentDeletion
from qumind.core.documents.hashing import hash_bytes, hash_text
from qumind.core.documents.models import DocumentFileOrigin
from qumind.core.documents.repo import ChunkRepo, DocumentFileRepo, DocumentRepo
from qumind.core.documents.schemas import CollectionUpsert, DocumentUpsert
from qumind.core.documents.service import DocumentService
from qumind.core.documents.storage import storage_key
from qumind.core.ingestion.chunker import StructureAwareChunker
from qumind.core.ingestion.service import IndexingService, IndexOutcome, IndexResult
from qumind.core.llm.embedder import Embedder
from qumind.core.llm.errors import ModelUnavailable
from qumind.core.llm.schemas import Embeddings
from qumind.core.llm.structured import MAX_REPAIRS
from qumind.core.llm.usage import UsageRecorder
from qumind.core.metering.service import MeteringService
from qumind.core.net import AddressPolicy
from qumind.core.tenancy.errors import NamespacePurging
from qumind.core.topics.extractor import TopicExtractor
from qumind.core.topics.service import TopicService
from tests.fakes.file_store import FakeFileStore
from tests.fakes.model_server import DEFAULT_ROLE_MODELS, FakeModelServer, SchemaViolation
from tests.integration.seeding import (
    owner_engine,
    seed_client_app,
    seed_namespace,
    set_namespace_status,
)
from tests.integration.topic_stack import (
    EXTRACTOR_MODEL,
    gateway_for,
    indexing_server,
    role_models,
    topic_extractor,
)
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration

COLLECTION = "handbook"
DOC = "intro"
EMBEDDER_MODEL = DEFAULT_ROLE_MODELS[ModelRole.EMBEDDER]
MARKDOWN = (
    "# Fotosintesis\n\nTumbuhan mengubah cahaya menjadi energi.\n\n## Klorofil\n\nMenyerap cahaya."
)
MARKDOWN_V2 = "# Respirasi\n\nSel melepaskan energi dari glukosa.\n"
TWO_GROUPS = "# Satu\n\nIsi pertama.\n\n# Dua\n\nIsi kedua.\n"
DOCUMENTS = DocumentRepo()
CHUNKS = ChunkRepo()
FILES = DocumentFileRepo()

type Hook = Callable[[], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class World:
    app: uuid.UUID
    ns_a: uuid.UUID
    ns_b: uuid.UUID


@dataclass
class HookedEmbedder:
    """Wraps the real ``Embedder`` (fake model server) with counters and test hooks."""

    inner: Embedder
    calls: int = 0
    before: Hook | None = None
    fail_with: Exception | None = None
    nan_vectors: bool = False

    async def embed(self, texts: Sequence[str], *, recorder: UsageRecorder) -> Embeddings:
        self.calls += 1
        if self.before is not None:
            await self.before()
        if self.fail_with is not None:
            raise self.fail_with
        result = await self.inner.embed(texts, recorder=recorder)
        if self.nan_vectors:
            bad = tuple((math.nan, *v[1:]) for v in result.vectors)
            return Embeddings(model=result.model, vectors=bad)
        return result


@dataclass
class Rig:
    db: Database
    world: World
    store: FakeFileStore
    server: FakeModelServer
    embedder: HookedEmbedder
    documents: DocumentService
    deletion: DocumentDeletion
    extractor: TopicExtractor
    service: IndexingService
    superuser_url: str
    ns: uuid.UUID = field(init=False)

    def __post_init__(self) -> None:
        self.ns = self.world.ns_a

    def ctx(self, ns: uuid.UUID | None = None) -> RlsContext:
        return RlsContext(namespace_id=ns or self.ns)

    async def put(self, content: str | None, **kw: object) -> uuid.UUID:
        body = {} if content is None else {"content": content}
        async with self.db.unit_of_work(self.ctx()) as s:
            await self.documents.upsert_collection(s, self.ns, COLLECTION, CollectionUpsert())
            result = await self.documents.upsert_document(
                s,
                self.world.app,
                self.ns,
                COLLECTION,
                DOC,
                DocumentUpsert.model_validate({**body, **kw}),
            )
        return result.document_id

    async def put_hash(self, content: str, **kw: object) -> tuple[uuid.UUID, str]:
        return await self.put(content, **kw), hash_text(content)

    async def index(
        self, doc: uuid.UUID, content_hash: str, ns: uuid.UUID | None = None
    ) -> IndexResult:
        return await self.service.index_document(ns or self.ns, doc, content_hash)

    async def row(self, doc: uuid.UUID) -> dict[str, object]:
        async with self.db.unit_of_work(self.ctx()) as s:
            res = await s.execute(
                text(
                    "SELECT status, content_hash, indexed_content_hash, index_error "
                    "FROM document WHERE id = :i"
                ),
                {"i": doc},
            )
            return dict(res.mappings().one())

    async def chunk_hashes(self, doc: uuid.UUID) -> dict[str, int]:
        async with self.db.unit_of_work(self.ctx()) as s:
            res = await s.execute(
                text(
                    "SELECT content_hash, count(*) AS n FROM chunk WHERE document_id = :i "
                    "GROUP BY content_hash"
                ),
                {"i": doc},
            )
            return {r.content_hash: r.n for r in res}

    async def scalar(self, sql: str) -> object:
        async with self.db.unit_of_work(self.ctx()) as s:
            return (await s.execute(text(sql))).scalar_one()

    async def open_app_transactions(self) -> int:
        """App-role sessions sitting in an open transaction right now (via a superuser)."""
        engine = create_engine(SecretStr(self.superuser_url), pool_size=1)
        try:
            async with engine.connect() as conn:
                res = await conn.execute(
                    text(
                        "SELECT count(*) FROM pg_stat_activity WHERE usename = 'qumind_app' "
                        "AND state LIKE 'idle in transaction%'"
                    )
                )
                return int(res.scalar_one())
        finally:
            await engine.dispose()


def make_service(
    db: Database,
    store: FakeFileStore,
    embedder: HookedEmbedder,
    chunker: StructureAwareChunker,
    extractor: TopicExtractor,
) -> IndexingService:
    return IndexingService(
        db=db,
        file_store=store,
        embedder=embedder,
        chunker=chunker,
        recorders=MeteringService(db, role_models(), "USD"),
        topic_extractor=extractor,
    )


@pytest.fixture
async def world(migrated_db: DbUrls) -> World:
    async with owner_engine(migrated_db) as eng:
        app = await seed_client_app(eng, "a")
        return World(
            app=app,
            ns_a=await seed_namespace(eng, app, "a"),
            ns_b=await seed_namespace(eng, app, "b"),
        )


@pytest.fixture
async def rig(app_db: Database, world: World, migrated_db: DbUrls) -> AsyncIterator[Rig]:
    server = indexing_server()
    store = FakeFileStore()
    async with server.client(timeout=None) as client:
        gateway = gateway_for(client)
        embedder = HookedEmbedder(Embedder(gateway, dimensions=1024))
        chunker = StructureAwareChunker(ChunkingSettings(), max_chunks=100)
        extractor = topic_extractor(gateway)
        yield Rig(
            db=app_db,
            world=world,
            store=store,
            server=server,
            embedder=embedder,
            documents=DocumentService(
                max_document_bytes=100_000,
                max_file_bytes=100_000,
                file_store=store,
                fetch_policy=AddressPolicy.from_settings(FetchSettings()),
            ),
            deletion=DocumentDeletion(file_store=store, topics=TopicService(TopicSettings())),
            extractor=extractor,
            service=make_service(app_db, store, embedder, chunker, extractor),
            superuser_url=migrated_db.superuser,
        )


async def test_index_writes_chunks_swaps_hash_and_marks_indexed(rig: Rig) -> None:
    doc, h1 = await rig.put_hash(MARKDOWN)

    result = await rig.index(doc, h1)

    row = await rig.row(doc)
    assert result.outcome is IndexOutcome.INDEXED
    assert result.chunk_count >= 1
    assert (row["status"], row["indexed_content_hash"], row["index_error"]) == ("indexed", h1, None)
    assert await rig.chunk_hashes(doc) == {h1: result.chunk_count}
    assert await rig.scalar("SELECT DISTINCT embedding_model FROM chunk") == EMBEDDER_MODEL


async def test_indexing_meters_embed_calls_against_document_and_collection_keys(rig: Rig) -> None:
    doc, h1 = await rig.put_hash(MARKDOWN)

    await rig.index(doc, h1)

    async with rig.db.unit_of_work(rig.ctx()) as s:
        rows = (await s.execute(text("SELECT * FROM usage_event"))).mappings().all()
    assert sorted(r["role"] for r in rows) == ["embedder", "embedder", "topic_extractor"]
    assert {(r["source"], r["document_id"]) for r in rows} == {("indexing", doc)}
    assert {(r["document_key"], r["collection_key"]) for r in rows} == {(DOC, COLLECTION)}


async def test_unchanged_content_hash_makes_zero_embed_calls(rig: Rig) -> None:
    doc, h1 = await rig.put_hash(MARKDOWN)
    await rig.index(doc, h1)
    calls, requests = rig.embedder.calls, len(rig.server.requests)

    result = await rig.index(doc, h1)

    assert result.outcome is IndexOutcome.ALREADY_INDEXED
    assert (rig.embedder.calls, len(rig.server.requests)) == (calls, requests)


async def test_duplicate_task_for_indexed_hash_is_noop(rig: Rig) -> None:
    doc, h1 = await rig.put_hash(MARKDOWN)
    await rig.index(doc, h1)
    async with rig.db.unit_of_work(rig.ctx()) as s:
        before = await CHUNKS.list_version(s, rig.ns, doc, h1)

    result = await rig.index(doc, h1)

    async with rig.db.unit_of_work(rig.ctx()) as s:
        after = await CHUNKS.list_version(s, rig.ns, doc, h1)
    assert result.outcome is IndexOutcome.ALREADY_INDEXED
    assert [c.id for c in after] == [c.id for c in before]


async def test_stale_index_task_is_noop(rig: Rig) -> None:
    doc, h1 = await rig.put_hash(MARKDOWN)
    await rig.put(MARKDOWN_V2)

    result = await rig.index(doc, h1)

    assert result.outcome is IndexOutcome.STALE
    assert rig.embedder.calls == 0
    assert await rig.chunk_hashes(doc) == {}


async def test_previous_version_served_until_swap(rig: Rig) -> None:
    doc, h1 = await rig.put_hash(MARKDOWN)
    await rig.index(doc, h1)
    _, h2 = await rig.put_hash(MARKDOWN_V2)
    seen: list[tuple[object, dict[str, int]]] = []

    async def peek() -> None:
        seen.append((((await rig.row(doc))["indexed_content_hash"]), await rig.chunk_hashes(doc)))

    rig.embedder.before = peek

    result = await rig.index(doc, h2)

    # Every model call of the run (chunks, then topics) sees only v1 chunks, still served.
    assert len(seen) == 2
    assert all(entry == (h1, {h1: seen[0][1][h1]}) for entry in seen)
    assert result.outcome is IndexOutcome.INDEXED
    assert (await rig.row(doc))["indexed_content_hash"] == h2
    assert list(await rig.chunk_hashes(doc)) == [h2]


async def test_concurrent_runs_for_same_document_do_not_duplicate_chunks(rig: Rig) -> None:
    doc, h1 = await rig.put_hash(MARKDOWN)

    results = await asyncio.gather(*(rig.index(doc, h1) for _ in range(4)))

    outcomes = sorted(r.outcome for r in results)
    indexed = next(r for r in results if r.outcome is IndexOutcome.INDEXED)
    assert outcomes == [IndexOutcome.ALREADY_INDEXED] * 3 + [IndexOutcome.INDEXED]
    assert await rig.chunk_hashes(doc) == {h1: indexed.chunk_count}
    # Current behaviour, recorded honestly: the build phase is not serialized, so parallel
    # runs for one hash may each embed (rig.embedder.calls is between 1 and 4); the swap
    # re-check discards the losers. Serializing builds is enqueue dedup's job (P1-28/P1-41).


async def test_loser_of_parallel_run_with_failing_model_call_leaves_document_indexed(
    rig: Rig,
) -> None:
    doc, h1 = await rig.put_hash(MARKDOWN)
    error = ModelUnavailable(ModelRole.EMBEDDER, attempts=3)
    winner: list[IndexResult] = []

    async def winner_indexes_then_loser_fails() -> None:
        rig.embedder.before = None
        winner.append(await rig.index(doc, h1))
        rig.embedder.fail_with = error  # only the loser's model call fails

    rig.embedder.before = winner_indexes_then_loser_fails

    result = await rig.index(doc, h1)

    row = await rig.row(doc)
    assert winner[0].outcome is IndexOutcome.INDEXED
    assert result.outcome is IndexOutcome.ALREADY_INDEXED
    assert (row["status"], row["indexed_content_hash"], row["index_error"]) == ("indexed", h1, None)
    assert await rig.chunk_hashes(doc) == {h1: winner[0].chunk_count}


async def test_parse_failure_marks_document_failed(rig: Rig) -> None:
    bad = b"\xff\xfe\x00 not utf-8 \xc3\x28"
    doc = await _seed_upload(rig, bad, "text/plain")

    result = await rig.index(doc, hash_bytes(bad))

    row = await rig.row(doc)
    assert (result.outcome, result.error_code) == (IndexOutcome.FAILED, "document_unreadable")
    assert row["status"] == "failed"
    assert isinstance(row["index_error"], dict)
    assert row["index_error"]["code"] == "document_unreadable"
    assert rig.embedder.calls == 0


@pytest.mark.parametrize(
    ("data", "mime", "code"),
    [
        (b"   \n\n  ", "text/plain", "no_extractable_text"),
        (b"\x89PNG....", "image/png", "unsupported_media_type"),
    ],
)
async def test_unparseable_sources_record_their_error_code(
    rig: Rig, data: bytes, mime: str, code: str
) -> None:
    doc = await _seed_upload(rig, data, mime)

    result = await rig.index(doc, hash_bytes(data))

    assert (result.outcome, result.error_code) == (IndexOutcome.FAILED, code)
    assert (await rig.row(doc))["status"] == "failed"


async def test_too_many_chunks_marks_failed_without_truncation(rig: Rig) -> None:
    rig.service = make_service(
        rig.db,
        rig.store,
        rig.embedder,
        StructureAwareChunker(ChunkingSettings(), max_chunks=1),
        rig.extractor,
    )
    doc, h1 = await rig.put_hash(TWO_GROUPS)

    result = await rig.index(doc, h1)

    row = await rig.row(doc)
    assert (result.outcome, result.error_code) == (IndexOutcome.FAILED, "too_many_chunks")
    assert row["status"] == "failed"
    assert row["index_error"] == {
        "code": "too_many_chunks",
        "message": "The document is too large to index",
        "data": {"max_chunks": 1},
    }
    assert await rig.chunk_hashes(doc) == {}


async def test_failed_run_leaves_no_partial_chunks_and_keeps_previous_version(rig: Rig) -> None:
    doc, h1 = await rig.put_hash(MARKDOWN)
    await rig.index(doc, h1)
    v1_chunks = (await rig.chunk_hashes(doc))[h1]
    _, h2 = await rig.put_hash(TWO_GROUPS)
    rig.embedder.nan_vectors = True  # rejected by the chunk repo mid-swap

    result = await rig.index(doc, h2)

    row = await rig.row(doc)
    assert (result.outcome, result.error_code) == (IndexOutcome.FAILED, "embedding_not_finite")
    assert (row["status"], row["indexed_content_hash"]) == ("failed", h1)
    assert await rig.chunk_hashes(doc) == {h1: v1_chunks}


async def test_model_failure_marks_failed_with_model_error_code(rig: Rig) -> None:
    rig.embedder.fail_with = ModelUnavailable(ModelRole.EMBEDDER, attempts=3)
    doc, h1 = await rig.put_hash(MARKDOWN)

    result = await rig.index(doc, h1)

    assert (result.outcome, result.error_code) == (IndexOutcome.FAILED, "model_unavailable")
    assert await rig.chunk_hashes(doc) == {}


async def test_reindex_after_failure_succeeds(rig: Rig) -> None:
    rig.embedder.fail_with = ModelUnavailable(ModelRole.EMBEDDER, attempts=3)
    doc, h1 = await rig.put_hash(MARKDOWN)
    await rig.index(doc, h1)
    rig.embedder.fail_with = None
    await rig.put(MARKDOWN)  # same content: reindex_queued, status back to pending
    assert (await rig.row(doc))["status"] == "pending"

    result = await rig.index(doc, h1)

    row = await rig.row(doc)
    assert result.outcome is IndexOutcome.INDEXED
    assert (row["status"], row["indexed_content_hash"], row["index_error"]) == ("indexed", h1, None)


async def test_content_reverted_to_served_version_heals_pending_status(rig: Rig) -> None:
    doc, h1 = await rig.put_hash(MARKDOWN)
    await rig.index(doc, h1)
    await rig.put(MARKDOWN_V2)
    await rig.put(MARKDOWN)  # back to the served bytes; status is pending again
    calls = rig.embedder.calls

    result = await rig.index(doc, h1)

    assert result.outcome is IndexOutcome.ALREADY_INDEXED
    assert (await rig.row(doc))["status"] == "indexed"
    assert rig.embedder.calls == calls


async def test_indexing_aborts_when_namespace_purging(rig: Rig, migrated_db: DbUrls) -> None:
    doc, h1 = await rig.put_hash(MARKDOWN)
    async with owner_engine(migrated_db) as eng:
        await set_namespace_status(eng, rig.world.app, rig.ns, "purging")

    with pytest.raises(NamespacePurging):
        await rig.index(doc, h1)

    assert rig.embedder.calls == 0


async def test_purge_during_run_aborts_swap_and_writes_no_chunks(
    rig: Rig, migrated_db: DbUrls
) -> None:
    doc, h1 = await rig.put_hash(MARKDOWN)

    async def purge() -> None:
        async with owner_engine(migrated_db) as eng:
            await set_namespace_status(eng, rig.world.app, rig.ns, "purging")

    rig.embedder.before = purge

    with pytest.raises(NamespacePurging):
        await rig.index(doc, h1)

    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        count = (await conn.execute(text("SELECT count(*) FROM chunk"))).scalar_one()
    assert count == 0


@pytest.mark.parametrize(
    ("content", "mime", "expect_trail"),
    [(MARKDOWN, None, ("Fotosintesis",)), ("Plain note without headings.", "text/plain", ())],
    ids=["inline_markdown", "inline_text"],
)
async def test_indexes_bytes_of_current_source_by_mime_type_inline(
    rig: Rig, content: str, mime: str | None, expect_trail: tuple[str, ...]
) -> None:
    extra = {} if mime is None else {"content_type": mime}
    doc, h1 = await rig.put_hash(content, **extra)

    await rig.index(doc, h1)

    async with rig.db.unit_of_work(rig.ctx()) as s:
        chunks = await CHUNKS.list_version(s, rig.ns, doc, h1)
    assert tuple(chunks[0].heading_trail[:1]) == expect_trail
    assert any(content.splitlines()[-1].strip() in c.text for c in chunks)


async def test_indexes_uploaded_file_row_through_the_same_path(rig: Rig) -> None:
    data = b"Catatan unggahan tentang akar."
    doc = await _seed_upload(rig, data, "text/plain")

    result = await rig.index(doc, hash_bytes(data))

    assert result.outcome is IndexOutcome.INDEXED
    async with rig.db.unit_of_work(rig.ctx()) as s:
        chunks = await CHUNKS.list_version(s, rig.ns, doc, hash_bytes(data))
    assert "Catatan unggahan" in chunks[0].text


async def test_newer_put_during_run_discards_run_at_swap(rig: Rig) -> None:
    doc, h1 = await rig.put_hash(MARKDOWN)
    h2 = hash_text(MARKDOWN_V2)

    async def newer_put() -> None:
        await rig.put(MARKDOWN_V2)

    rig.embedder.before = newer_put

    result = await rig.index(doc, h1)

    row = await rig.row(doc)
    assert result.outcome is IndexOutcome.STALE
    assert await rig.chunk_hashes(doc) == {}
    assert (row["content_hash"], row["indexed_content_hash"], row["status"]) == (
        h2,
        None,
        "pending",
    )
    rig.embedder.before = None
    assert (await rig.index(doc, h2)).outcome is IndexOutcome.INDEXED


async def test_missing_source_object_marks_failed_source_unavailable(rig: Rig) -> None:
    doc, h1 = await rig.put_hash(MARKDOWN)
    rig.store.objects.clear()

    result = await rig.index(doc, h1)

    assert (result.outcome, result.error_code) == (IndexOutcome.FAILED, "source_unavailable")
    assert (await rig.row(doc))["status"] == "failed"
    assert rig.embedder.calls == 0


async def test_source_hash_mismatch_marks_failed_source_unavailable(rig: Rig) -> None:
    doc, h1 = await rig.put_hash(MARKDOWN)
    for key in rig.store.objects:
        rig.store.objects[key] = b"# Tampered\n\nOther bytes.\n"

    result = await rig.index(doc, h1)

    row = await rig.row(doc)
    assert (result.outcome, result.error_code) == (IndexOutcome.FAILED, "source_unavailable")
    assert row["index_error"] == {
        "code": "source_unavailable",
        "message": "The document source is unavailable",
    }


async def test_missing_object_for_superseded_hash_is_noop(rig: Rig) -> None:
    doc, h1 = await rig.put_hash(MARKDOWN)
    store = rig.store
    original_get = store.get

    async def get_after_newer_put(key: str) -> bytes:
        await rig.put(MARKDOWN_V2)  # the document moves on while the run reads its source
        store.objects.pop(key, None)
        return await original_get(key)

    store.get = get_after_newer_put  # type: ignore[method-assign]  # test seam

    result = await rig.index(doc, h1)

    row = await rig.row(doc)
    assert result.outcome is IndexOutcome.STALE
    assert (row["status"], row["index_error"]) == ("pending", None)


async def test_no_transaction_held_during_embed_calls(rig: Rig) -> None:
    doc, h1 = await rig.put_hash(MARKDOWN)
    open_during: dict[str, int] = {}
    original_get = rig.store.get

    async def probe_embed() -> None:
        open_during["embed"] = await rig.open_app_transactions()

    async def probe_get(key: str) -> bytes:
        open_during["file_read"] = await rig.open_app_transactions()
        return await original_get(key)

    rig.embedder.before = probe_embed
    rig.store.get = probe_get  # type: ignore[method-assign]  # test seam

    result = await rig.index(doc, h1)

    assert result.outcome is IndexOutcome.INDEXED
    assert open_during == {"file_read": 0, "embed": 0}


async def test_indexing_another_namespaces_document_does_nothing(rig: Rig) -> None:
    doc, h1 = await rig.put_hash(MARKDOWN)

    result = await rig.index(doc, h1, ns=rig.world.ns_b)

    assert result.outcome is IndexOutcome.MISSING
    assert rig.embedder.calls == 0
    assert (await rig.row(doc))["status"] == "pending"


async def test_document_repo_index_methods_are_namespace_isolated(rig: Rig) -> None:
    doc, h1 = await rig.put_hash(MARKDOWN)
    other = rig.world.ns_b

    async with rig.db.unit_of_work(rig.ctx(other)) as s:
        read = await DOCUMENTS.get_by_id(s, other, doc, for_update=True)
        indexed = await DOCUMENTS.mark_indexed(s, other, doc, content_hash=h1)
        failed = await DOCUMENTS.mark_failed(
            s, other, doc, content_hash=h1, index_error={"code": "x"}
        )
    # Even with ns_a's RLS context, a call naming ns_b must not touch the row.
    async with rig.db.unit_of_work(rig.ctx()) as s:
        read_cross = await DOCUMENTS.get_by_id(s, other, doc)
        indexed_cross = await DOCUMENTS.mark_indexed(s, other, doc, content_hash=h1)

    assert (read, indexed, failed, read_cross, indexed_cross) == (None, False, False, None, False)
    assert (await rig.row(doc))["status"] == "pending"


async def _seed_upload(rig: Rig, data: bytes, mime: str) -> uuid.UUID:
    """A document whose current source is an uploaded file row (no inline ``PUT`` content)."""
    doc = await rig.put(None)
    content_hash = hash_bytes(data)
    async with rig.db.unit_of_work(rig.ctx()) as s:
        collection_id = (await s.execute(text("SELECT id FROM collection"))).scalar_one()
        file_id = uuid.uuid4()
        key = storage_key(rig.world.app, rig.ns, collection_id, doc, file_id)
        await rig.store.put(key, data)
        await FILES.insert(
            s,
            rig.ns,
            doc,
            file_id=file_id,
            origin=DocumentFileOrigin.UPLOAD,
            storage_key=key,
            mime_type=mime,
            size_bytes=len(data),
            content_hash=content_hash,
        )
        await s.execute(
            text("UPDATE document SET content_hash = :h WHERE id = :i"),
            {"h": content_hash, "i": doc},
        )
    return doc


async def test_open_transaction_probe_sees_an_open_app_transaction(rig: Rig) -> None:
    async with rig.db.unit_of_work(rig.ctx()) as s:
        await s.execute(text("SELECT 1"))

        open_count = await rig.open_app_transactions()

    assert open_count >= 1


# --- topics (plan P1-34) --------------------------------------------------------------


def _topic_reply(prefix: str) -> dict[str, object]:
    return {
        "topics": [
            {"label": f"{prefix} {n}", "description": f"About {prefix} {n}.", "chunk_ordinals": [0]}
            for n in "ABC"
        ]
    }


async def _topics(rig: Rig) -> dict[str, int]:
    """``label -> document_count`` of every topic in the namespace."""
    async with rig.db.unit_of_work(rig.ctx()) as s:
        rows = await s.execute(text("SELECT label, document_count FROM topic"))
        return {r.label: r.document_count for r in rows}


async def _links_for(rig: Rig, doc: uuid.UUID) -> list[str]:
    """Labels of the topics linked to the document's chunks, one per link."""
    async with rig.db.unit_of_work(rig.ctx()) as s:
        rows = await s.execute(
            text(
                "SELECT t.label FROM topic_chunk tc JOIN topic t ON t.id = tc.topic_id "
                "JOIN chunk c ON c.id = tc.chunk_id WHERE c.document_id = :d ORDER BY t.label"
            ),
            {"d": doc},
        )
        return [r.label for r in rows]


async def test_indexing_links_topics_to_the_chunks_they_cite(rig: Rig) -> None:
    doc, h1 = await rig.put_hash(MARKDOWN)

    await rig.index(doc, h1)

    assert await _topics(rig) == {"Topic A": 1, "Topic B": 1, "Topic C": 1}
    assert len(await _links_for(rig, doc)) >= 3


async def test_reindex_removes_old_topic_links(rig: Rig) -> None:
    doc, h1 = await rig.put_hash(MARKDOWN)
    await rig.index(doc, h1)
    _, h2 = await rig.put_hash(MARKDOWN_V2)
    rig.server.script(EXTRACTOR_MODEL, _topic_reply("Respirasi"))

    await rig.index(doc, h2)

    assert set(await _links_for(rig, doc)) == {"Respirasi A", "Respirasi B", "Respirasi C"}
    counts = await _topics(rig)
    assert [counts[f"Topic {n}"] for n in "ABC"] == [0, 0, 0]  # kept, but orphaned (A12)
    assert [counts[f"Respirasi {n}"] for n in "ABC"] == [1, 1, 1]


async def test_failed_topic_extraction_keeps_previous_version_and_its_topics(rig: Rig) -> None:
    doc, h1 = await rig.put_hash(MARKDOWN)
    await rig.index(doc, h1)
    _, h2 = await rig.put_hash(MARKDOWN_V2)
    rig.server.script(EXTRACTOR_MODEL, *[SchemaViolation()] * (MAX_REPAIRS + 1))

    result = await rig.index(doc, h2)

    row = await rig.row(doc)
    assert (result.outcome, result.error_code) == (IndexOutcome.FAILED, "structured_output_invalid")
    assert (row["status"], row["indexed_content_hash"]) == ("failed", h1)
    assert await _topics(rig) == {"Topic A": 1, "Topic B": 1, "Topic C": 1}
    assert await rig.chunk_hashes(doc) == {h1: (await rig.chunk_hashes(doc))[h1]}


async def test_delete_document_detaches_its_topics_and_recounts(rig: Rig) -> None:
    doc, h1 = await rig.put_hash(MARKDOWN)
    await rig.index(doc, h1)

    async with rig.db.unit_of_work(rig.ctx()) as s:
        await rig.deletion.delete_document(s, rig.world.app, rig.ns, COLLECTION, DOC)

    assert await _topics(rig) == {"Topic A": 0, "Topic B": 0, "Topic C": 0}
    assert await rig.scalar("SELECT count(*) FROM topic_chunk") == 0


async def test_second_document_with_same_concepts_merges_into_the_same_topics(rig: Rig) -> None:
    doc, h1 = await rig.put_hash(MARKDOWN)
    await rig.index(doc, h1)
    async with rig.db.unit_of_work(rig.ctx()) as s:
        other = await rig.documents.upsert_document(
            s,
            rig.world.app,
            rig.ns,
            COLLECTION,
            "other",
            DocumentUpsert.model_validate({"content": MARKDOWN_V2}),
        )

    await rig.index(other.document_id, hash_text(MARKDOWN_V2))

    assert await _topics(rig) == {"Topic A": 2, "Topic B": 2, "Topic C": 2}
