"""Schema and RLS tests for migration 0007: topic, topic_alias, topic_chunk (plan P1-31)."""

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

DIM = 1024
MODEL = "qwen3-embedding-0.6b"
TABLES = ("topic", "topic_alias", "topic_chunk")
COUNT_SQL = {t: text(f"SELECT count(*) FROM {t}") for t in TABLES}  # noqa: S608  # fixed names
DELETE_SQL = {t: text(f"DELETE FROM {t}") for t in TABLES}  # noqa: S608  # fixed names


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


async def _scalar(app_db: Database, ns: uuid.UUID, sql: str, **params: object) -> uuid.UUID:
    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        return (await session.execute(text(sql), {"ns": ns, **params})).scalar_one()


async def _collection(app_db: Database, ns: uuid.UUID, key: str = "c") -> uuid.UUID:
    return await _scalar(
        app_db,
        ns,
        "INSERT INTO collection (namespace_id, external_key) VALUES (:ns, :k) RETURNING id",
        k=key,
    )


async def _topic(
    app_db: Database,
    ns: uuid.UUID,
    collection_id: uuid.UUID,
    *,
    label: str = "t",
    embedding: str | None = None,
    model: str = MODEL,
) -> uuid.UUID:
    return await _scalar(
        app_db,
        ns,
        "INSERT INTO topic (namespace_id, collection_id, label, description, embedding, "
        "embedding_model) VALUES (:ns, :c, :l, 'd', CAST(:e AS vector), :m) RETURNING id",
        c=collection_id,
        l=label,
        e=embedding or vec(1.0),
        m=model,
    )


async def _chunk(app_db: Database, ns: uuid.UUID, collection_id: uuid.UUID) -> uuid.UUID:
    document_id = await _scalar(
        app_db,
        ns,
        "INSERT INTO document (namespace_id, collection_id, external_key) "
        "VALUES (:ns, :c, 'd') RETURNING id",
        c=collection_id,
    )
    return await _scalar(
        app_db,
        ns,
        "INSERT INTO chunk (namespace_id, collection_id, document_id, content_hash, ordinal, "
        "text, token_count, embedding, embedding_model) "
        "VALUES (:ns, :c, :d, 'h', 0, 't', 1, CAST(:e AS vector), :m) RETURNING id",
        c=collection_id,
        d=document_id,
        e=vec(1.0),
        m=MODEL,
    )


async def _alias(
    app_db: Database, ns: uuid.UUID, canonical_id: uuid.UUID, old_id: uuid.UUID | None = None
) -> uuid.UUID:
    old = old_id or uuid.uuid4()
    await _scalar(
        app_db,
        ns,
        "INSERT INTO topic_alias (old_topic_id, namespace_id, canonical_topic_id) "
        "VALUES (:o, :ns, :t) RETURNING old_topic_id",
        o=old,
        t=canonical_id,
    )
    return old


async def _link(
    app_db: Database,
    ns: uuid.UUID,
    topic_id: uuid.UUID,
    chunk_id: uuid.UUID,
    weight: float = 0.5,
) -> None:
    await _scalar(
        app_db,
        ns,
        "INSERT INTO topic_chunk (topic_id, chunk_id, namespace_id, weight) "
        "VALUES (:t, :ch, :ns, :w) RETURNING topic_id",
        t=topic_id,
        ch=chunk_id,
        w=weight,
    )


async def _seed_all(app_db: Database, ns: uuid.UUID) -> dict[str, uuid.UUID]:
    collection_id = await _collection(app_db, ns)
    topic_id = await _topic(app_db, ns, collection_id)
    chunk_id = await _chunk(app_db, ns, collection_id)
    await _alias(app_db, ns, topic_id)
    await _link(app_db, ns, topic_id, chunk_id)
    return {"collection": collection_id, "topic": topic_id, "chunk": chunk_id}


async def _regclass(migrated_db: DbUrls, table: str) -> str | None:
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        return (await conn.execute(text(f"SELECT to_regclass('public.{table}')"))).scalar_one()


async def test_topic_tables_up_down_up(migrated_db: DbUrls) -> None:
    await asyncio.to_thread(downgrade_base, migrated_db.owner)
    gone = [await _regclass(migrated_db, t) for t in TABLES]
    await asyncio.to_thread(upgrade_head, migrated_db.owner)
    await asyncio.to_thread(downgrade_base, migrated_db.owner)
    await asyncio.to_thread(upgrade_head, migrated_db.owner)

    found = [await _regclass(migrated_db, t) for t in TABLES]
    assert gone == [None, None, None]
    assert found == list(TABLES)


async def test_downgrade_to_0006_drops_only_topic_tables(migrated_db: DbUrls) -> None:
    await asyncio.to_thread(downgrade_base, migrated_db.owner, "0006")
    try:
        topics = [await _regclass(migrated_db, t) for t in TABLES]
        chunk = await _regclass(migrated_db, "chunk")
    finally:
        await asyncio.to_thread(upgrade_head, migrated_db.owner)

    assert topics == [None, None, None]
    assert chunk == "chunk"


@pytest.mark.parametrize("table", TABLES)
async def test_topic_tables_rls_enabled_forced_with_fail_closed_policy(
    migrated_db: DbUrls, table: str
) -> None:
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        flags = (
            await conn.execute(
                text("SELECT relrowsecurity, relforcerowsecurity FROM pg_class WHERE relname = :t"),
                {"t": table},
            )
        ).one()
        policy = (
            await conn.execute(
                text("SELECT qual FROM pg_policies WHERE tablename = :t"), {"t": table}
            )
        ).scalar_one()

    assert tuple(flags) == (True, True)
    assert "NULLIF" in policy
    assert "app.namespace_id" in policy


@pytest.mark.parametrize("table", TABLES)
async def test_topic_tables_namespace_id_is_not_null_and_fk_restrict(
    migrated_db: DbUrls, table: str
) -> None:
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        nullable = (
            await conn.execute(
                text(
                    "SELECT is_nullable FROM information_schema.columns "
                    "WHERE table_name = :t AND column_name = 'namespace_id'"
                ),
                {"t": table},
            )
        ).scalar_one()
        delete_rule = (
            await conn.execute(
                text(
                    "SELECT rc.delete_rule FROM information_schema.referential_constraints rc "
                    "JOIN information_schema.table_constraints tc "
                    "ON tc.constraint_name = rc.constraint_name "
                    "JOIN information_schema.constraint_column_usage ccu "
                    "ON ccu.constraint_name = rc.constraint_name "
                    "WHERE tc.table_name = :t AND ccu.table_name = 'namespace'"
                ),
                {"t": table},
            )
        ).scalar_one()

    assert (nullable, delete_rule) == ("NO", "RESTRICT")


async def test_topic_has_hnsw_cosine_and_collection_indexes(migrated_db: DbUrls) -> None:
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        defs = (
            (await conn.execute(text("SELECT indexdef FROM pg_indexes WHERE tablename = 'topic'")))
            .scalars()
            .all()
        )

    assert any("USING hnsw" in d and "vector_cosine_ops" in d and "(embedding" in d for d in defs)
    assert any("(namespace_id, collection_id)" in d for d in defs)


@pytest.mark.parametrize("table", TABLES)
async def test_namespace_cannot_read_another_namespaces_rows(
    app_db: Database, world: dict[str, uuid.UUID], table: str
) -> None:
    ns_a, ns_b = world["ns_a"], world["ns_b"]
    await _seed_all(app_db, ns_a)

    async with app_db.unit_of_work(RlsContext(namespace_id=ns_b)) as session:
        seen = (await session.execute(COUNT_SQL[table])).scalar_one()
    async with app_db.unit_of_work(RlsContext(namespace_id=ns_a)) as session:
        own = (await session.execute(COUNT_SQL[table])).scalar_one()

    assert (seen, own) == (0, 1)


@pytest.mark.parametrize(
    ("table", "update_sql"),
    [
        ("topic", "UPDATE topic SET document_count = 9"),
        ("topic_alias", "UPDATE topic_alias SET canonical_topic_id = canonical_topic_id"),
        ("topic_chunk", "UPDATE topic_chunk SET weight = 0.9"),
    ],
)
async def test_namespace_cannot_update_or_delete_another_namespaces_rows(
    app_db: Database, world: dict[str, uuid.UUID], table: str, update_sql: str
) -> None:
    ns_a, ns_b = world["ns_a"], world["ns_b"]
    await _seed_all(app_db, ns_a)

    async with app_db.unit_of_work(RlsContext(namespace_id=ns_b)) as session:
        updated = (await session.execute(text(update_sql))).rowcount
        deleted = (await session.execute(DELETE_SQL[table])).rowcount
    async with app_db.unit_of_work(RlsContext(namespace_id=ns_a)) as session:
        remaining = (await session.execute(COUNT_SQL[table])).scalar_one()

    assert (updated, deleted, remaining) == (0, 0, 1)


async def test_insert_topic_for_other_namespace_rejected_by_rls(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns_a, ns_b = world["ns_a"], world["ns_b"]
    collection_id = await _collection(app_db, ns_a)

    with pytest.raises(DBAPIError, match="row-level security"):
        async with app_db.unit_of_work(RlsContext(namespace_id=ns_b)) as session:
            await session.execute(
                text(
                    "INSERT INTO topic (namespace_id, collection_id, label, description, "
                    "embedding, embedding_model) "
                    "VALUES (:ns, :c, 'l', 'd', CAST(:e AS vector), :m)"
                ),
                {"ns": ns_a, "c": collection_id, "e": vec(1.0), "m": MODEL},
            )


async def test_insert_alias_and_link_for_other_namespace_rejected_by_rls(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns_a, ns_b = world["ns_a"], world["ns_b"]
    ids = await _seed_all(app_db, ns_a)

    with pytest.raises(DBAPIError, match="row-level security"):
        async with app_db.unit_of_work(RlsContext(namespace_id=ns_b)) as session:
            await session.execute(
                text(
                    "INSERT INTO topic_alias (old_topic_id, namespace_id, canonical_topic_id) "
                    "VALUES (:o, :ns, :t)"
                ),
                {"o": uuid.uuid4(), "ns": ns_a, "t": ids["topic"]},
            )
    with pytest.raises(DBAPIError, match="row-level security"):
        async with app_db.unit_of_work(RlsContext(namespace_id=ns_b)) as session:
            await session.execute(
                text(
                    "INSERT INTO topic_chunk (topic_id, chunk_id, namespace_id, weight) "
                    "VALUES (:t, :ch, :ns, 1)"
                ),
                {"t": ids["topic"], "ch": ids["chunk"], "ns": ns_a},
            )


@pytest.mark.parametrize("table", TABLES)
async def test_unset_context_sees_no_rows(
    app_db: Database, world: dict[str, uuid.UUID], table: str
) -> None:
    await _seed_all(app_db, world["ns_a"])

    async with app_db.engine.connect() as conn:
        seen = (await conn.execute(COUNT_SQL[table])).scalar_one()

    assert seen == 0


async def test_topic_cannot_reference_collection_of_another_namespace(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns_a, ns_b = world["ns_a"], world["ns_b"]
    collection_a = await _collection(app_db, ns_a)

    with pytest.raises(IntegrityError):
        await _topic(app_db, ns_b, collection_a)


async def test_alias_and_link_cannot_reference_other_namespaces_topic_or_chunk(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns_a, ns_b = world["ns_a"], world["ns_b"]
    ids_a = await _seed_all(app_db, ns_a)
    collection_b = await _collection(app_db, ns_b)
    topic_b = await _topic(app_db, ns_b, collection_b)
    chunk_b = await _chunk(app_db, ns_b, collection_b)

    with pytest.raises(IntegrityError):
        await _alias(app_db, ns_b, ids_a["topic"])
    with pytest.raises(IntegrityError):
        await _link(app_db, ns_b, ids_a["topic"], chunk_b)
    with pytest.raises(IntegrityError):
        await _link(app_db, ns_b, topic_b, ids_a["chunk"])


async def test_deleting_collection_cascades_to_topics_aliases_and_links(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]
    ids = await _seed_all(app_db, ns)

    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        await session.execute(
            text("DELETE FROM collection WHERE id = :i"), {"i": ids["collection"]}
        )
        counts = [(await session.execute(COUNT_SQL[t])).scalar_one() for t in TABLES]

    assert counts == [0, 0, 0]


async def test_deleting_chunk_removes_only_its_topic_links(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]
    ids = await _seed_all(app_db, ns)

    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        await session.execute(text("DELETE FROM chunk WHERE id = :i"), {"i": ids["chunk"]})
        links = (await session.execute(text("SELECT count(*) FROM topic_chunk"))).scalar_one()
        topics = (await session.execute(text("SELECT count(*) FROM topic"))).scalar_one()

    assert (links, topics) == (0, 1)


async def test_deleting_topic_cascades_to_its_links_and_aliases(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]
    ids = await _seed_all(app_db, ns)

    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        await session.execute(text("DELETE FROM topic WHERE id = :i"), {"i": ids["topic"]})
        links = (await session.execute(text("SELECT count(*) FROM topic_chunk"))).scalar_one()
        aliases = (await session.execute(text("SELECT count(*) FROM topic_alias"))).scalar_one()

    assert (links, aliases) == (0, 0)


async def test_topic_rejects_wrong_embedding_dimension(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]
    collection_id = await _collection(app_db, ns)

    with pytest.raises(DBAPIError, match="expected 1024 dimensions"):
        await _topic(app_db, ns, collection_id, embedding="[1,2,3]")


async def test_topic_embedding_model_must_be_non_empty(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]
    collection_id = await _collection(app_db, ns)

    with pytest.raises(IntegrityError):
        await _topic(app_db, ns, collection_id, model="")


async def test_topic_label_must_be_non_empty(app_db: Database, world: dict[str, uuid.UUID]) -> None:
    ns = world["ns_a"]
    collection_id = await _collection(app_db, ns)

    with pytest.raises(IntegrityError):
        await _topic(app_db, ns, collection_id, label="")


async def test_topic_document_count_defaults_to_zero_and_is_non_negative(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]
    collection_id = await _collection(app_db, ns)
    topic_id = await _topic(app_db, ns, collection_id)

    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        count = (
            await session.execute(
                text("SELECT document_count FROM topic WHERE id = :i"), {"i": topic_id}
            )
        ).scalar_one()
    with pytest.raises(IntegrityError):
        async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
            await session.execute(text("UPDATE topic SET document_count = -1"))

    assert count == 0


async def test_alias_cannot_point_to_itself(app_db: Database, world: dict[str, uuid.UUID]) -> None:
    ns = world["ns_a"]
    topic_id = await _topic(app_db, ns, await _collection(app_db, ns))

    with pytest.raises(IntegrityError):
        await _alias(app_db, ns, topic_id, old_id=topic_id)


async def test_topic_chunk_weight_must_be_non_negative_and_pair_unique(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]
    ids = await _seed_all(app_db, ns)

    with pytest.raises(IntegrityError):
        await _link(app_db, ns, ids["topic"], ids["chunk"])  # pair already linked
    other = await _chunk_in_new_document(app_db, ns, ids["collection"])
    with pytest.raises(IntegrityError):
        await _link(app_db, ns, ids["topic"], other, weight=-0.1)


async def _chunk_in_new_document(
    app_db: Database, ns: uuid.UUID, collection_id: uuid.UUID
) -> uuid.UUID:
    document_id = await _scalar(
        app_db,
        ns,
        "INSERT INTO document (namespace_id, collection_id, external_key) "
        "VALUES (:ns, :c, 'other') RETURNING id",
        c=collection_id,
    )
    return await _scalar(
        app_db,
        ns,
        "INSERT INTO chunk (namespace_id, collection_id, document_id, content_hash, ordinal, "
        "text, token_count, embedding, embedding_model) "
        "VALUES (:ns, :c, :d, 'h', 0, 't', 1, CAST(:e AS vector), :m) RETURNING id",
        c=collection_id,
        d=document_id,
        e=vec(1.0),
        m=MODEL,
    )
