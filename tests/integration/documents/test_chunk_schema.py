import asyncio
import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from tests.integration.conftest import DbUrls, downgrade_base, upgrade_head
from tests.integration.seeding import owner_engine, seed_client_app, seed_namespace

pytestmark = pytest.mark.integration

DIM = 1024
MODEL = "qwen3-embedding-0.6b"


def vec(*head: float) -> str:
    """A 1024-dim pgvector literal starting with ``head`` and padded with zeros."""
    values = list(head) + [0.0] * (DIM - len(head))
    return "[" + ",".join(str(v) for v in values) + "]"


@pytest.fixture
async def world(migrated_db: DbUrls) -> dict[str, uuid.UUID]:
    async with owner_engine(migrated_db) as eng:
        app = await seed_client_app(eng, "a")
        return {
            "ns_a": await seed_namespace(eng, app, "a"),
            "ns_b": await seed_namespace(eng, app, "b"),
        }


async def _collection_and_document(
    app_db: Database, ns: uuid.UUID, key: str = "x"
) -> tuple[uuid.UUID, uuid.UUID]:
    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        collection_id = (
            await session.execute(
                text(
                    "INSERT INTO collection (namespace_id, external_key) "
                    "VALUES (:ns, :k) RETURNING id"
                ),
                {"ns": ns, "k": key},
            )
        ).scalar_one()
        document_id = (
            await session.execute(
                text(
                    "INSERT INTO document (namespace_id, collection_id, external_key) "
                    "VALUES (:ns, :c, :k) RETURNING id"
                ),
                {"ns": ns, "c": collection_id, "k": key},
            )
        ).scalar_one()
    return collection_id, document_id


_INSERT_CHUNK = text(
    "INSERT INTO chunk (namespace_id, collection_id, document_id, content_hash, ordinal, "
    "text, token_count, embedding, embedding_model, page_start, page_end) "
    "VALUES (:ns, :c, :d, :h, :o, 't', 3, CAST(:e AS vector), :m, :ps, :pe) RETURNING id"
)


async def _insert_chunk(
    app_db: Database,
    ns: uuid.UUID,
    collection_id: uuid.UUID,
    document_id: uuid.UUID,
    *,
    content_hash: str = "h1",
    ordinal: int = 0,
    embedding: str | None = None,
    model: str = MODEL,
    page_start: int | None = None,
    page_end: int | None = None,
) -> uuid.UUID:
    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        return (
            await session.execute(
                _INSERT_CHUNK,
                {
                    "ns": ns,
                    "c": collection_id,
                    "d": document_id,
                    "h": content_hash,
                    "o": ordinal,
                    "e": embedding or vec(1.0),
                    "m": model,
                    "ps": page_start,
                    "pe": page_end,
                },
            )
        ).scalar_one()


async def test_chunk_table_up_down_up(migrated_db: DbUrls) -> None:
    await asyncio.to_thread(downgrade_base, migrated_db.owner)
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        gone = (await conn.execute(text("SELECT to_regclass('public.chunk')"))).scalar_one()
    await asyncio.to_thread(upgrade_head, migrated_db.owner)
    await asyncio.to_thread(downgrade_base, migrated_db.owner)
    await asyncio.to_thread(upgrade_head, migrated_db.owner)

    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        found = (await conn.execute(text("SELECT to_regclass('public.chunk')"))).scalar_one()
    assert gone is None
    assert found == "chunk"


async def test_chunk_rls_enabled_and_forced(migrated_db: DbUrls) -> None:
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        row = (
            await conn.execute(
                text(
                    "SELECT relrowsecurity, relforcerowsecurity FROM pg_class "
                    "WHERE relname = 'chunk'"
                )
            )
        ).one()
    assert tuple(row) == (True, True)


async def test_chunk_has_created_at_and_updated_at(migrated_db: DbUrls) -> None:
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    "SELECT column_name, data_type, is_nullable, column_default "
                    "FROM information_schema.columns WHERE table_name = 'chunk' "
                    "AND column_name IN ('created_at', 'updated_at')"
                )
            )
        ).all()
    assert {r.column_name for r in rows} == {"created_at", "updated_at"}
    for row in rows:
        assert row.data_type == "timestamp with time zone"
        assert row.is_nullable == "NO"
        assert "now()" in row.column_default


async def test_namespace_cannot_read_another_namespaces_chunks(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns_a, ns_b = world["ns_a"], world["ns_b"]
    c, d = await _collection_and_document(app_db, ns_a)
    await _insert_chunk(app_db, ns_a, c, d)

    async with app_db.unit_of_work(RlsContext(namespace_id=ns_b)) as session:
        seen = (await session.execute(text("SELECT count(*) FROM chunk"))).scalar_one()
    async with app_db.unit_of_work(RlsContext(namespace_id=ns_a)) as session:
        own = (await session.execute(text("SELECT count(*) FROM chunk"))).scalar_one()

    assert (seen, own) == (0, 1)


async def test_namespace_cannot_update_or_delete_another_namespaces_chunks(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns_a, ns_b = world["ns_a"], world["ns_b"]
    c, d = await _collection_and_document(app_db, ns_a)
    await _insert_chunk(app_db, ns_a, c, d)

    async with app_db.unit_of_work(RlsContext(namespace_id=ns_b)) as session:
        updated = (await session.execute(text("UPDATE chunk SET token_count = 99"))).rowcount
        deleted = (await session.execute(text("DELETE FROM chunk"))).rowcount
    async with app_db.unit_of_work(RlsContext(namespace_id=ns_a)) as session:
        row = (await session.execute(text("SELECT token_count FROM chunk"))).scalar_one()

    assert (updated, deleted, row) == (0, 0, 3)


async def test_insert_chunk_for_other_namespace_rejected_by_rls(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns_a, ns_b = world["ns_a"], world["ns_b"]
    c, d = await _collection_and_document(app_db, ns_a)

    with pytest.raises(DBAPIError, match="row-level security"):
        async with app_db.unit_of_work(RlsContext(namespace_id=ns_b)) as session:
            await session.execute(
                _INSERT_CHUNK,
                {
                    "ns": ns_a,
                    "c": c,
                    "d": d,
                    "h": "h",
                    "o": 0,
                    "e": vec(1.0),
                    "m": MODEL,
                    "ps": None,
                    "pe": None,
                },
            )


async def test_unset_context_sees_no_chunks(app_db: Database, world: dict[str, uuid.UUID]) -> None:
    ns_a = world["ns_a"]
    c, d = await _collection_and_document(app_db, ns_a)
    await _insert_chunk(app_db, ns_a, c, d)

    async with app_db.engine.connect() as conn:
        seen = (await conn.execute(text("SELECT count(*) FROM chunk"))).scalar_one()

    assert seen == 0


async def test_chunk_cannot_reference_document_or_collection_of_another_namespace(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns_a, ns_b = world["ns_a"], world["ns_b"]
    c_a, d_a = await _collection_and_document(app_db, ns_a)
    c_b, d_b = await _collection_and_document(app_db, ns_b)

    with pytest.raises(IntegrityError):
        await _insert_chunk(app_db, ns_b, c_b, d_a)
    with pytest.raises(IntegrityError):
        await _insert_chunk(app_db, ns_b, c_a, d_b)


async def test_chunk_collection_must_match_its_documents_collection(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]
    _, d1 = await _collection_and_document(app_db, ns, "one")
    c2, _ = await _collection_and_document(app_db, ns, "two")

    with pytest.raises(IntegrityError):
        await _insert_chunk(app_db, ns, c2, d1)


async def test_deleting_collection_removes_its_chunks(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]
    c, d = await _collection_and_document(app_db, ns)
    await _insert_chunk(app_db, ns, c, d)

    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        await session.execute(text("DELETE FROM collection WHERE id = :i"), {"i": c})
        left = (await session.execute(text("SELECT count(*) FROM chunk"))).scalar_one()

    assert left == 0


async def test_old_and_new_content_versions_coexist_with_same_ordinal(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]
    c, d = await _collection_and_document(app_db, ns)
    await _insert_chunk(app_db, ns, c, d, content_hash="old", ordinal=0)
    await _insert_chunk(app_db, ns, c, d, content_hash="new", ordinal=0)

    with pytest.raises(IntegrityError):
        await _insert_chunk(app_db, ns, c, d, content_hash="new", ordinal=0)


async def test_deleting_document_cascades_to_chunks(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]
    c, d = await _collection_and_document(app_db, ns)
    await _insert_chunk(app_db, ns, c, d)

    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        await session.execute(text("DELETE FROM document WHERE id = :i"), {"i": d})
        left = (await session.execute(text("SELECT count(*) FROM chunk"))).scalar_one()

    assert left == 0


async def test_chunk_rejects_wrong_embedding_dimension(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]
    c, d = await _collection_and_document(app_db, ns)

    with pytest.raises(DBAPIError, match="expected 1024 dimensions"):
        await _insert_chunk(app_db, ns, c, d, embedding="[1,2,3]")


@pytest.mark.parametrize(
    ("page_start", "page_end", "valid"),
    [(None, None, True), (1, 1, True), (2, 5, True), (3, None, False), (5, 2, False)],
)
async def test_chunk_page_range_constraint(
    app_db: Database,
    world: dict[str, uuid.UUID],
    page_start: int | None,
    page_end: int | None,
    valid: bool,
) -> None:
    ns = world["ns_a"]
    c, d = await _collection_and_document(app_db, ns)

    if valid:
        await _insert_chunk(app_db, ns, c, d, page_start=page_start, page_end=page_end)
    else:
        with pytest.raises(IntegrityError):
            await _insert_chunk(app_db, ns, c, d, page_start=page_start, page_end=page_end)


_FILTERED_QUERY = (
    "SELECT id FROM chunk WHERE namespace_id = :ns AND collection_id = ANY(:cols) "
    "AND embedding_model = :m ORDER BY embedding <=> CAST(:q AS vector) LIMIT :k"
)


async def _bulk_chunks(
    app_db: Database,
    ns: uuid.UUID,
    collection_id: uuid.UUID,
    document_id: uuid.UUID,
    *,
    count: int,
    start_degrees: float,
) -> None:
    """Insert ``count`` unit vectors spread over a 30 degree arc starting at ``start_degrees``.

    Only the first two dimensions are non-zero, so the arcs are well separated clusters.
    """
    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        await session.execute(
            text(
                "INSERT INTO chunk (namespace_id, collection_id, document_id, content_hash, "
                "ordinal, text, token_count, embedding, embedding_model) "
                "SELECT :ns, :c, :d, 'h', g, 't', 1, "
                "CAST('[' || cos(radians(:s + 30.0 * g / :n)) || ',' "
                "|| sin(radians(:s + 30.0 * g / :n)) || repeat(',0', :rest) || ']' AS vector), "
                ":m FROM generate_series(0, :n - 1) AS g"
            ),
            {
                "ns": ns,
                "c": collection_id,
                "d": document_id,
                "s": start_degrees,
                "rest": DIM - 2,
                "m": MODEL,
                "n": count,
            },
        )


async def _analyze_chunk(migrated_db: DbUrls) -> None:
    async with owner_engine(migrated_db) as eng, eng.begin() as conn:
        await conn.execute(text("ANALYZE chunk"))


async def _force_ordered_index_path(session: AsyncSession) -> None:
    # On a tiny test table the planner would rather btree-filter then sort. Turning sorts
    # off leaves only index paths that deliver ORDER BY distance, i.e. the HNSW index.
    await session.execute(text("SET LOCAL enable_sort = off"))
    await session.execute(text("SET LOCAL enable_seqscan = off"))


async def test_filtered_vector_query_plan_applies_namespace_and_collection(
    app_db: Database, world: dict[str, uuid.UUID], migrated_db: DbUrls
) -> None:
    ns = world["ns_a"]
    c, d = await _collection_and_document(app_db, ns)
    await _bulk_chunks(app_db, ns, c, d, count=300, start_degrees=0.0)
    await _analyze_chunk(migrated_db)

    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        await _force_ordered_index_path(session)
        await session.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
        plan = "\n".join(
            (
                await session.execute(
                    text("EXPLAIN " + _FILTERED_QUERY),
                    {"ns": ns, "cols": [c], "m": MODEL, "q": vec(1.0, 0.0), "k": 10},
                )
            )
            .scalars()
            .all()
        )

    assert "Index Scan using ix_chunk_embedding_hnsw" in plan
    assert "namespace_id" in plan
    assert "collection_id" in plan
    assert "Sort" not in plan


async def test_selective_allow_list_still_returns_k_rows(
    app_db: Database, world: dict[str, uuid.UUID], migrated_db: DbUrls
) -> None:
    # B19: collection "far" is a small cluster away from the query, so a plain HNSW scan
    # (ef_search = 40 candidates, all from "near") filters every candidate out.
    ns = world["ns_a"]
    near_c, near_d = await _collection_and_document(app_db, ns, "near")
    far_c, far_d = await _collection_and_document(app_db, ns, "far")
    await _bulk_chunks(app_db, ns, near_c, near_d, count=400, start_degrees=0.0)
    await _bulk_chunks(app_db, ns, far_c, far_d, count=20, start_degrees=150.0)
    await _analyze_chunk(migrated_db)
    k = 10
    params = {"ns": ns, "cols": [far_c], "m": MODEL, "q": vec(1.0, 0.0), "k": k}

    async def run(iterative: bool) -> int:
        async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
            await _force_ordered_index_path(session)
            if iterative:
                await session.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
            return len((await session.execute(text(_FILTERED_QUERY), params)).all())

    without = await run(iterative=False)
    with_iterative = await run(iterative=True)

    assert with_iterative == k
    assert without < k
