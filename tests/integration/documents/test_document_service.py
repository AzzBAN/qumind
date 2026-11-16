"""Documents service and repos against real Postgres, as the non-owner app role."""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import text

from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.documents.errors import CollectionNotFound, DocumentNotFound
from qumind.core.documents.models import DocumentStatus
from qumind.core.documents.repo import CollectionRepo, DocumentRepo, StorageDeletionRepo
from qumind.core.documents.schemas import (
    CollectionUpsert,
    DocumentChanges,
    DocumentOutcome,
    DocumentUpsert,
)
from qumind.core.documents.service import DocumentService
from qumind.core.documents.storage import storage_prefix
from qumind.core.tenancy.errors import NamespacePurging
from tests.integration.conftest import DbUrls
from tests.integration.seeding import (
    owner_engine,
    seed_client_app,
    seed_namespace,
    set_namespace_status,
)

pytestmark = pytest.mark.integration

SVC = DocumentService(max_document_bytes=1000)
COLLECTIONS = CollectionRepo()
DOCUMENTS = DocumentRepo()
DELETIONS = StorageDeletionRepo()


@dataclass(frozen=True, slots=True)
class World:
    app: uuid.UUID
    ns_a: uuid.UUID
    ns_b: uuid.UUID

    def ctx(self, ns: uuid.UUID) -> RlsContext:
        return RlsContext(namespace_id=ns)


@pytest.fixture
async def world(migrated_db: DbUrls) -> World:
    async with owner_engine(migrated_db) as eng:
        app = await seed_client_app(eng, "a")
        return World(
            app=app,
            ns_a=await seed_namespace(eng, app, "a"),
            ns_b=await seed_namespace(eng, app, "b"),
        )


async def _put(
    db: Database, w: World, ns: uuid.UUID, content: str | None = "hello", **kw: object
) -> DocumentOutcome:
    async with db.unit_of_work(w.ctx(ns)) as s:
        await SVC.upsert_collection(s, ns, "c", CollectionUpsert())
        result = await SVC.upsert_document(
            s, ns, "c", "d", DocumentUpsert.model_validate({"content": content, **kw})
        )
    return result.outcome


async def _count(db: Database, ns: uuid.UUID, table: str) -> int:
    async with db.unit_of_work(RlsContext(namespace_id=ns)) as s:
        count = (await s.execute(text(f"SELECT count(*) FROM {table}"))).scalar_one()  # noqa: S608
    assert isinstance(count, int)
    return count


async def test_upsert_lifecycle_persists_outcomes(app_db: Database, world: World) -> None:
    created = await _put(app_db, world, world.ns_a, "hello")
    unchanged_pending = await _put(app_db, world, world.ns_a, "hello")
    async with app_db.unit_of_work(world.ctx(world.ns_a)) as s:
        await s.execute(
            text("UPDATE document SET indexed_content_hash = content_hash, status = 'indexed'")
        )
    unchanged = await _put(app_db, world, world.ns_a, "hello")
    meta = await _put(app_db, world, world.ns_a, None, metadata={"k": "v"}, title="T")
    changed = await _put(app_db, world, world.ns_a, "new text")

    assert created is DocumentOutcome.CREATED
    assert unchanged_pending is DocumentOutcome.REINDEX_QUEUED  # hash not yet indexed (D16)
    assert unchanged is DocumentOutcome.UNCHANGED
    assert meta is DocumentOutcome.METADATA_CHANGED
    assert changed is DocumentOutcome.CONTENT_CHANGED


async def test_failed_document_same_content_is_requeued_and_error_cleared(
    app_db: Database, world: World
) -> None:
    await _put(app_db, world, world.ns_a, "hello")
    async with app_db.unit_of_work(world.ctx(world.ns_a)) as s:
        await s.execute(
            text("""UPDATE document SET status = 'failed', index_error = '{"code":"x"}'""")
        )

    outcome = await _put(app_db, world, world.ns_a, "hello")

    async with app_db.unit_of_work(world.ctx(world.ns_a)) as s:
        row = (await s.execute(text("SELECT status, index_error FROM document"))).one()
    assert outcome is DocumentOutcome.REINDEX_QUEUED
    assert (row.status, row.index_error) == (DocumentStatus.PENDING, None)


async def test_stale_source_updated_at_leaves_row_untouched(app_db: Database, world: World) -> None:
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    await _put(app_db, world, world.ns_a, "hello", source_updated_at=t0)

    outcome = await _put(
        app_db, world, world.ns_a, "other", source_updated_at=t0 - timedelta(days=1)
    )

    async with app_db.unit_of_work(world.ctx(world.ns_a)) as s:
        stored = (await s.execute(text("SELECT source_updated_at FROM document"))).scalar_one()
    assert outcome is DocumentOutcome.STALE_IGNORED
    assert stored == t0


async def test_delete_collection_hard_deletes_documents_and_files(
    app_db: Database, world: World
) -> None:
    await _put(app_db, world, world.ns_a, "hello")
    async with app_db.unit_of_work(world.ctx(world.ns_a)) as s:
        await s.execute(
            text(
                "INSERT INTO document_file (namespace_id, document_id, origin, storage_key, "
                "mime_type, size_bytes, content_hash) "
                "SELECT namespace_id, id, 'upload', 'k/1', 'text/plain', 1, 'h' "
                "FROM document"
            )
        )
    async with app_db.unit_of_work(world.ctx(world.ns_a)) as s:
        collection = await COLLECTIONS.get_by_key(s, world.ns_a, "c")
        assert collection is not None
        deletion = await SVC.delete_collection(s, world.app, world.ns_a, "c")

    assert deletion.storage_prefix == storage_prefix(world.app, world.ns_a, collection.id)
    assert [await _count(app_db, world.ns_a, t) for t in ("collection", "document")] == [0, 0]
    assert await _count(app_db, world.ns_a, "document_file") == 0
    assert await _count(app_db, world.ns_a, "storage_deletion") == 1


async def test_delete_writes_storage_deletion_in_same_transaction(
    app_db: Database, world: World
) -> None:
    await _put(app_db, world, world.ns_a, "hello")

    class Boom(Exception):  # noqa: N818
        pass

    async def delete_then_fail() -> None:
        async with app_db.unit_of_work(world.ctx(world.ns_a)) as s:
            await SVC.delete_document(s, world.app, world.ns_a, "c", "d")
            raise Boom  # rolls back both the delete and the outbox row

    with pytest.raises(Boom):
        await delete_then_fail()

    assert await _count(app_db, world.ns_a, "document") == 1
    assert await _count(app_db, world.ns_a, "storage_deletion") == 0

    async with app_db.unit_of_work(world.ctx(world.ns_a)) as s:
        await SVC.delete_document(s, world.app, world.ns_a, "c", "d")

    assert await _count(app_db, world.ns_a, "document") == 0
    assert await _count(app_db, world.ns_a, "storage_deletion") == 1


async def test_delete_keeps_usage_events(app_db: Database, world: World) -> None:
    await _put(app_db, world, world.ns_a, "hello")
    async with app_db.unit_of_work(world.ctx(world.ns_a)) as s:
        document_id = (await s.execute(text("SELECT id FROM document"))).scalar_one()
        await s.execute(
            text(
                "INSERT INTO usage_event (namespace_id, source, document_id, document_key, "
                "collection_key, role, model, input_tokens, output_tokens, duration_ms, "
                "cost_micros, currency, outcome, has_server_usage) VALUES "
                "(:ns, 'indexing', :d, 'd', 'c', 'embedder', 'm', 1, 0, 1, 0, 'USD', "
                "'succeeded', true)"
            ),
            {"ns": world.ns_a, "d": document_id},
        )

    async with app_db.unit_of_work(world.ctx(world.ns_a)) as s:
        await SVC.delete_collection(s, world.app, world.ns_a, "c")

    assert await _count(app_db, world.ns_a, "document") == 0
    assert await _count(app_db, world.ns_a, "usage_event") == 1


async def test_writes_rejected_when_namespace_purging(
    app_db: Database, world: World, migrated_db: DbUrls
) -> None:
    async with owner_engine(migrated_db) as eng:
        await set_namespace_status(eng, world.app, world.ns_a, "purging")

    with pytest.raises(NamespacePurging):
        await _put(app_db, world, world.ns_a, "hello")


async def test_missing_collection_and_document_are_not_found(
    app_db: Database, world: World
) -> None:
    async with app_db.unit_of_work(world.ctx(world.ns_a)) as s:
        with pytest.raises(CollectionNotFound):
            await SVC.upsert_document(s, world.ns_a, "nope", "d", DocumentUpsert(content="x"))
        await SVC.upsert_collection(s, world.ns_a, "c", CollectionUpsert())
        with pytest.raises(DocumentNotFound):
            await SVC.delete_document(s, world.app, world.ns_a, "c", "nope")


async def test_concurrent_creates_of_same_document_both_succeed(
    app_db: Database, world: World
) -> None:
    import asyncio

    async with app_db.unit_of_work(world.ctx(world.ns_a)) as s:
        await SVC.upsert_collection(s, world.ns_a, "c", CollectionUpsert())

    async def put() -> DocumentOutcome:
        async with app_db.unit_of_work(world.ctx(world.ns_a)) as s:
            return (
                await SVC.upsert_document(s, world.ns_a, "c", "d", DocumentUpsert(content="same"))
            ).outcome

    outcomes = await asyncio.gather(put(), put())

    assert DocumentOutcome.CREATED in outcomes
    assert await _count(app_db, world.ns_a, "document") == 1


# --- cross-namespace isolation (read, update, delete) as the non-owner role -----------------


async def _seed_b(app_db: Database, w: World) -> tuple[uuid.UUID, uuid.UUID, uuid.UUID]:
    await _put(app_db, w, w.ns_b, "hello")
    async with app_db.unit_of_work(w.ctx(w.ns_b)) as s:
        col = await COLLECTIONS.get_by_key(s, w.ns_b, "c")
        assert col is not None
        doc = await DOCUMENTS.get_by_key(s, w.ns_b, col.id, "d")
        assert doc is not None
        deletion = await DELETIONS.insert(s, w.ns_b, "p/")
        return col.id, doc.id, deletion.id


async def test_collection_repo_isolation_read_update_delete(app_db: Database, world: World) -> None:
    col_b, _, _ = await _seed_b(app_db, world)

    async with app_db.unit_of_work(world.ctx(world.ns_a)) as s:
        by_key = await COLLECTIONS.get_by_key(s, world.ns_a, "c")
        by_id = await COLLECTIONS.get_by_id(s, world.ns_a, col_b)
        deleted = await COLLECTIONS.delete(s, world.ns_a, col_b)
        # same key in A is a different row: upserting never touches B's collection
        mine = await COLLECTIONS.upsert(s, world.ns_a, "c", title="A", metadata=None)

    async with app_db.unit_of_work(world.ctx(world.ns_b)) as s:
        theirs = await COLLECTIONS.get_by_id(s, world.ns_b, col_b)
    assert (by_key, by_id, deleted) == (None, None, False)
    assert mine.id != col_b
    assert theirs is not None
    assert theirs.title is None


async def test_collection_repo_rejects_cross_namespace_even_with_b_context(
    app_db: Database, world: World
) -> None:
    """Explicit namespace_id filter works without RLS help (context B, argument A)."""
    col_b, _, _ = await _seed_b(app_db, world)

    async with app_db.unit_of_work(world.ctx(world.ns_b)) as s:
        assert await COLLECTIONS.get_by_id(s, world.ns_a, col_b) is None
        assert await COLLECTIONS.delete(s, world.ns_a, col_b) is False
        assert await COLLECTIONS.get_by_id(s, world.ns_b, col_b) is not None


async def test_document_repo_isolation_read_update_delete(app_db: Database, world: World) -> None:
    col_b, doc_b, _ = await _seed_b(app_db, world)

    async with app_db.unit_of_work(world.ctx(world.ns_b)) as s:
        # explicit filter alone (RLS context is B, arguments say A)
        assert await DOCUMENTS.get_by_id(s, world.ns_a, doc_b) is None
        assert await DOCUMENTS.get_by_key(s, world.ns_a, col_b, "d") is None
        assert await DOCUMENTS.list_by_collection(s, world.ns_a, col_b) == []
        assert (
            await DOCUMENTS.apply_changes(s, world.ns_a, doc_b, DocumentChanges(title="x")) is None
        )
        assert await DOCUMENTS.delete(s, world.ns_a, doc_b) is False
    async with app_db.unit_of_work(world.ctx(world.ns_a)) as s:
        # RLS alone hides the row from context A even when arguments name B
        assert await DOCUMENTS.get_by_id(s, world.ns_b, doc_b) is None
        assert await DOCUMENTS.delete(s, world.ns_b, doc_b) is False
    async with app_db.unit_of_work(world.ctx(world.ns_b)) as s:
        row = await DOCUMENTS.get_by_id(s, world.ns_b, doc_b)
    assert row is not None
    assert row.title is None


async def test_storage_deletion_repo_isolation_read_update_delete(
    app_db: Database, world: World
) -> None:
    _, _, deletion_b = await _seed_b(app_db, world)
    later = datetime.now(UTC) + timedelta(hours=1)

    async with app_db.unit_of_work(world.ctx(world.ns_b)) as s:
        assert await DELETIONS.get(s, world.ns_a, deletion_b) is None
        assert await DELETIONS.list_for_namespace(s, world.ns_a) == []
        assert (
            await DELETIONS.record_failure(
                s, world.ns_a, deletion_b, error="e", next_attempt_at=later
            )
            is None
        )
        assert await DELETIONS.delete(s, world.ns_a, deletion_b) is False
    async with app_db.unit_of_work(world.ctx(world.ns_a)) as s:
        assert await DELETIONS.get(s, world.ns_b, deletion_b) is None
        assert await DELETIONS.delete(s, world.ns_b, deletion_b) is False
        mine = await DELETIONS.insert(s, world.ns_a, "mine/")
    async with app_db.unit_of_work(world.ctx(world.ns_b)) as s:
        row = await DELETIONS.get(s, world.ns_b, deletion_b)
    assert row is not None
    assert (row.attempts, row.last_error) == (0, None)
    assert mine.namespace_id == world.ns_a


async def test_storage_deletion_failure_bumps_attempts_and_delete_removes(
    app_db: Database, world: World
) -> None:
    later = datetime.now(UTC) + timedelta(hours=1)
    async with app_db.unit_of_work(world.ctx(world.ns_a)) as s:
        row = await DELETIONS.insert(s, world.ns_a, "p/")
        failed = await DELETIONS.record_failure(
            s, world.ns_a, row.id, error="disk", next_attempt_at=later
        )
        assert failed is not None
        assert (failed.attempts, failed.last_error, failed.next_attempt_at) == (1, "disk", later)
        assert await DELETIONS.delete(s, world.ns_a, row.id) is True
        assert await DELETIONS.get(s, world.ns_a, row.id) is None
