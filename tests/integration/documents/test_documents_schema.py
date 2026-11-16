import asyncio
import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, IntegrityError

from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from tests.integration.conftest import DbUrls, downgrade_base, upgrade_head
from tests.integration.seeding import owner_engine, seed_client_app, seed_namespace

pytestmark = pytest.mark.integration

TABLES = ("collection", "document", "document_file", "storage_deletion")


@pytest.fixture
async def world(migrated_db: DbUrls) -> dict[str, uuid.UUID]:
    async with owner_engine(migrated_db) as eng:
        app = await seed_client_app(eng, "a")
        return {
            "ns_a": await seed_namespace(eng, app, "a"),
            "ns_b": await seed_namespace(eng, app, "b"),
        }


async def _insert_collection(app_db: Database, ns: uuid.UUID, key: str = "c") -> uuid.UUID:
    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        return (
            await session.execute(
                text(
                    "INSERT INTO collection (namespace_id, external_key) "
                    "VALUES (:ns, :k) RETURNING id"
                ),
                {"ns": ns, "k": key},
            )
        ).scalar_one()


async def _insert_document(
    app_db: Database, ns: uuid.UUID, collection_id: uuid.UUID, key: str = "d"
) -> uuid.UUID:
    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        return (
            await session.execute(
                text(
                    "INSERT INTO document (namespace_id, collection_id, external_key) "
                    "VALUES (:ns, :c, :k) RETURNING id"
                ),
                {"ns": ns, "c": collection_id, "k": key},
            )
        ).scalar_one()


async def _insert_file(
    app_db: Database,
    ns: uuid.UUID,
    document_id: uuid.UUID,
    *,
    origin: str = "upload",
    superseded: bool = False,
) -> None:
    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        await session.execute(
            text(
                "INSERT INTO document_file (namespace_id, document_id, origin, storage_key, "
                "mime_type, size_bytes, content_hash, status, source_url, superseded_at) "
                "VALUES (:ns, :d, :o, :sk, 'text/plain', 1, 'h', 'stored', "
                "CASE WHEN :o = 'fetch' THEN 'https://example.com/f' END, "
                "CASE WHEN :sup THEN now() END)"
            ),
            {
                "ns": ns,
                "d": document_id,
                "o": origin,
                "sk": f"k/{uuid.uuid4()}",
                "sup": superseded,
            },
        )


async def _insert_deletion(app_db: Database, ns: uuid.UUID) -> None:
    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        await session.execute(
            text("INSERT INTO storage_deletion (namespace_id, storage_prefix) VALUES (:ns, 'p/')"),
            {"ns": ns},
        )


async def _seed_all(app_db: Database, ns: uuid.UUID) -> None:
    collection_id = await _insert_collection(app_db, ns)
    document_id = await _insert_document(app_db, ns, collection_id)
    await _insert_file(app_db, ns, document_id)
    await _insert_deletion(app_db, ns)


async def test_documents_tables_up_down_up(migrated_db: DbUrls) -> None:
    await asyncio.to_thread(downgrade_base, migrated_db.owner)
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        gone = [
            (await conn.execute(text(f"SELECT to_regclass('public.{t}')"))).scalar_one()
            for t in TABLES
        ]
    await asyncio.to_thread(upgrade_head, migrated_db.owner)
    await asyncio.to_thread(downgrade_base, migrated_db.owner)
    await asyncio.to_thread(upgrade_head, migrated_db.owner)

    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        found = [
            (await conn.execute(text(f"SELECT to_regclass('public.{t}')"))).scalar_one()
            for t in TABLES
        ]
    assert gone == [None] * 4
    assert found == list(TABLES)


async def test_rls_enabled_and_forced_on_every_documents_table(migrated_db: DbUrls) -> None:
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    "SELECT relname, relrowsecurity, relforcerowsecurity FROM pg_class "
                    "WHERE relname = ANY(:t)"
                ),
                {"t": list(TABLES)},
            )
        ).all()
    assert sorted(r[0] for r in rows) == sorted(TABLES)
    assert all(r[1] and r[2] for r in rows)


@pytest.mark.parametrize("table", TABLES)
async def test_namespace_cannot_read_another_namespaces_rows(
    app_db: Database, world: dict[str, uuid.UUID], table: str
) -> None:
    await _seed_all(app_db, world["ns_a"])
    await _seed_all(app_db, world["ns_b"])
    count = text(f"SELECT count(*) FROM {table}")  # noqa: S608  # parametrized constant

    async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_a"])) as session:
        seen_a = (await session.execute(count)).scalar_one()
    async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_b"])) as session:
        seen_b = (await session.execute(count)).scalar_one()
    async with app_db.engine.connect() as conn:
        seen_unset = (await conn.execute(count)).scalar_one()

    assert (seen_a, seen_b, seen_unset) == (1, 1, 0)


@pytest.mark.parametrize(
    ("table", "update"),
    [
        ("collection", "UPDATE collection SET title = 'x'"),
        ("document", "UPDATE document SET title = 'x'"),
        ("document_file", "UPDATE document_file SET status = 'stored'"),
        ("storage_deletion", "UPDATE storage_deletion SET attempts = 9"),
    ],
)
async def test_namespace_cannot_update_or_delete_another_namespaces_rows(
    app_db: Database, world: dict[str, uuid.UUID], table: str, update: str
) -> None:
    await _seed_all(app_db, world["ns_a"])

    async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_b"])) as session:
        updated = (await session.execute(text(update))).rowcount  # type: ignore[attr-defined]  # reason: CursorResult
        deleted = (await session.execute(text(f"DELETE FROM {table}"))).rowcount  # type: ignore[attr-defined]  # noqa: S608  # reason: CursorResult
    async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_a"])) as session:
        left = (await session.execute(text(f"SELECT count(*) FROM {table}"))).scalar_one()  # noqa: S608

    assert (updated, deleted, left) == (0, 0, 1)


async def test_insert_for_other_namespace_rejected_by_rls(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_a"])) as session:
        with pytest.raises(DBAPIError):
            await session.execute(
                text(
                    "INSERT INTO storage_deletion (namespace_id, storage_prefix) VALUES (:ns, 'p/')"
                ),
                {"ns": world["ns_b"]},
            )


async def test_document_cannot_reference_collection_of_another_namespace(
    app_db: Database, world: dict[str, uuid.UUID], migrated_db: DbUrls
) -> None:
    collection_b = await _insert_collection(app_db, world["ns_b"])

    with pytest.raises(IntegrityError):
        await _insert_document(app_db, world["ns_a"], collection_b)


async def test_external_keys_unique_per_scope(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    c1 = await _insert_collection(app_db, world["ns_a"], "same")
    await _insert_collection(app_db, world["ns_b"], "same")  # other namespace: allowed
    await _insert_document(app_db, world["ns_a"], c1, "d")

    with pytest.raises(IntegrityError):
        await _insert_collection(app_db, world["ns_a"], "same")
    with pytest.raises(IntegrityError):
        await _insert_document(app_db, world["ns_a"], c1, "d")


async def test_deleting_collection_cascades_to_documents_and_files(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]
    collection_id = await _insert_collection(app_db, ns)
    document_id = await _insert_document(app_db, ns, collection_id)
    await _insert_file(app_db, ns, document_id)

    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        await session.execute(text("DELETE FROM collection WHERE id = :i"), {"i": collection_id})
        left = [
            (await session.execute(text(f"SELECT count(*) FROM {t}"))).scalar_one()  # noqa: S608
            for t in ("document", "document_file")
        ]

    assert left == [0, 0]


@pytest.mark.parametrize("table", TABLES)
async def test_every_documents_table_has_created_at_and_updated_at(
    migrated_db: DbUrls, table: str
) -> None:
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    "SELECT column_name, data_type, is_nullable, column_default "
                    "FROM information_schema.columns WHERE table_name = :t "
                    "AND column_name IN ('created_at', 'updated_at')"
                ),
                {"t": table},
            )
        ).all()

    assert {r.column_name for r in rows} == {"created_at", "updated_at"}
    for row in rows:
        assert row.data_type == "timestamp with time zone"
        assert row.is_nullable == "NO"
        assert "now()" in row.column_default


async def _document(app_db: Database, ns: uuid.UUID) -> uuid.UUID:
    return await _insert_document(app_db, ns, await _insert_collection(app_db, ns))


async def test_document_file_allows_one_current_source_per_document(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]
    document_id = await _document(app_db, ns)
    other_id = await _insert_document(app_db, ns, await _insert_collection(app_db, ns, "c2"), "d2")
    await _insert_file(app_db, ns, document_id)
    await _insert_file(app_db, ns, other_id)  # another document may have its own current row

    with pytest.raises(IntegrityError, match="uq_document_file_namespace_id_document_id_current"):
        await _insert_file(app_db, ns, document_id, origin="inline")


async def test_document_file_allows_many_superseded_rows(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]
    document_id = await _document(app_db, ns)

    for origin in ("inline", "upload", "fetch"):
        await _insert_file(app_db, ns, document_id, origin=origin, superseded=True)
    await _insert_file(app_db, ns, document_id)  # plus one current

    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        total = (await session.execute(text("SELECT count(*) FROM document_file"))).scalar_one()
    assert total == 4


async def test_document_file_rejects_unknown_origin(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]
    document_id = await _document(app_db, ns)

    with pytest.raises(IntegrityError, match="ck_document_file_origin_valid"):
        await _insert_file(app_db, ns, document_id, origin="scrape")
