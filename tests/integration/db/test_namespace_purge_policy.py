"""Migration 0009: owner-only DELETE path for a purging namespace (spec §6.13, D15, D17, D24)."""

import asyncio
import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncConnection

from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from tests.integration.seeding import (
    owner_engine,
    seed_client_app,
    seed_job,
    seed_namespace,
    set_namespace_status,
)
from tests.support.postgres import DbUrls, downgrade_base, upgrade_head

pytestmark = pytest.mark.integration

# Children first: the order purge must delete in (FKs are ON DELETE RESTRICT to namespace).
_PURGE_TABLES = (
    "usage_event",
    "webhook_delivery",
    "storage_deletion",
    "topic_chunk",
    "topic_alias",
    "topic",
    "chunk",
    "document_file",
    "document",
    "collection",
    "job",
)
_VECTOR = "[" + ",".join(["0"] * 1024) + "]"


async def _set_ns(conn: AsyncConnection, ns: uuid.UUID) -> None:
    await conn.execute(text("SELECT set_config('app.namespace_id', :n, true)"), {"n": str(ns)})


async def _seed_rows(urls: DbUrls, app: uuid.UUID, ns: uuid.UUID) -> None:
    """One row in every purge table for ``ns`` (job via the shared seeder)."""
    async with owner_engine(urls) as eng:
        job = await seed_job(eng, app, ns)
        async with eng.begin() as conn:
            await _set_ns(conn, ns)
            params = {"ns": ns, "job": job, "vec": _VECTOR, "key": str(uuid.uuid4())}
            coll = (
                await conn.execute(
                    text(
                        "INSERT INTO collection (namespace_id, external_key) "
                        "VALUES (:ns, 'c') RETURNING id"
                    ),
                    params,
                )
            ).scalar_one()
            doc = (
                await conn.execute(
                    text(
                        "INSERT INTO document (namespace_id, collection_id, external_key) "
                        "VALUES (:ns, :c, 'd') RETURNING id"
                    ),
                    {**params, "c": coll},
                )
            ).scalar_one()
            await conn.execute(
                text(
                    "INSERT INTO document_file (namespace_id, document_id, origin, storage_key, "
                    "mime_type, size_bytes, content_hash, status) "
                    "VALUES (:ns, :d, 'inline', :key, 'text/plain', 1, 'h', 'stored')"
                ),
                {**params, "d": doc},
            )
            chunk = (
                await conn.execute(
                    text(
                        "INSERT INTO chunk (namespace_id, collection_id, document_id, "
                        "content_hash, ordinal, text, token_count, embedding, embedding_model) "
                        "VALUES (:ns, :c, :d, 'h', 0, 't', 1, CAST(:vec AS vector), 'm') "
                        "RETURNING id"
                    ),
                    {**params, "c": coll, "d": doc},
                )
            ).scalar_one()
            topics = []
            for label in ("t1", "t2"):
                topics.append(
                    (
                        await conn.execute(
                            text(
                                "INSERT INTO topic (namespace_id, collection_id, label, "
                                "description, embedding, embedding_model) "
                                "VALUES (:ns, :c, :l, 'x', CAST(:vec AS vector), 'm') "
                                "RETURNING id"
                            ),
                            {**params, "c": coll, "l": label},
                        )
                    ).scalar_one()
                )
            await conn.execute(
                text(
                    "INSERT INTO topic_chunk (topic_id, chunk_id, namespace_id, weight) "
                    "VALUES (:t, :ch, :ns, 1)"
                ),
                {**params, "t": topics[0], "ch": chunk},
            )
            await conn.execute(
                text(
                    "INSERT INTO topic_alias (old_topic_id, namespace_id, canonical_topic_id) "
                    "VALUES (gen_random_uuid(), :ns, :t)"
                ),
                {**params, "t": topics[0]},
            )
            await conn.execute(
                text(
                    "INSERT INTO storage_deletion (namespace_id, storage_prefix) VALUES (:ns, 'p')"
                ),
                params,
            )
            await conn.execute(
                text("INSERT INTO webhook_delivery (namespace_id, job_id) VALUES (:ns, :job)"),
                params,
            )
            await conn.execute(
                text(
                    "INSERT INTO usage_event (namespace_id, source, job_id, job_attempt, role, "
                    "model, input_tokens, output_tokens, duration_ms, cost_micros, currency, "
                    "outcome, has_server_usage) VALUES (:ns, 'job', :job, 1, 'generator', 'm', "
                    "1, 2, 3, 4, 'USD', 'succeeded', true)"
                ),
                params,
            )


async def _count(urls: DbUrls, ns: uuid.UUID, table: str) -> int:
    async with owner_engine(urls) as eng, eng.begin() as conn:
        await _set_ns(conn, ns)
        # table is a module constant, never input
        return int((await conn.execute(text(f"SELECT count(*) FROM {table}"))).scalar_one())  # noqa: S608


@pytest.fixture
async def world(migrated_db: DbUrls) -> dict[str, uuid.UUID]:
    async with owner_engine(migrated_db) as eng:
        app = await seed_client_app(eng, "a")
        ns_a = await seed_namespace(eng, app, "a")
        ns_b = await seed_namespace(eng, app, "b")
    await _seed_rows(migrated_db, app, ns_a)
    await _seed_rows(migrated_db, app, ns_b)
    return {"app": app, "ns_a": ns_a, "ns_b": ns_b}


async def _delete_namespace(urls: DbUrls, context_ns: uuid.UUID, target: uuid.UUID) -> int:
    async with owner_engine(urls) as eng, eng.begin() as conn:
        await _set_ns(conn, context_ns)
        result = await conn.execute(text("DELETE FROM namespace WHERE id = :i"), {"i": target})
        return int(result.rowcount)


@pytest.fixture
async def bare(migrated_db: DbUrls) -> dict[str, uuid.UUID]:
    """Child-free namespaces (the namespace FKs are RESTRICT), two of them purging."""
    async with owner_engine(migrated_db) as eng:
        app = await seed_client_app(eng, "p")
        ids = {
            "app": app,
            "purging": await seed_namespace(eng, app, "purging"),
            "other_purging": await seed_namespace(eng, app, "other"),
            "active": await seed_namespace(eng, app, "active"),
        }
        await set_namespace_status(eng, app, ids["purging"], "purging")
        await set_namespace_status(eng, app, ids["other_purging"], "purging")
    return ids


async def test_owner_deletes_purging_namespace_row(
    migrated_db: DbUrls, bare: dict[str, uuid.UUID]
) -> None:
    deleted = await _delete_namespace(migrated_db, bare["purging"], bare["purging"])

    assert deleted == 1


async def test_owner_cannot_delete_active_namespace_row(
    migrated_db: DbUrls, bare: dict[str, uuid.UUID]
) -> None:
    deleted = await _delete_namespace(migrated_db, bare["active"], bare["active"])

    assert deleted == 0


async def test_owner_cannot_delete_another_namespace_row(
    migrated_db: DbUrls, bare: dict[str, uuid.UUID]
) -> None:
    deleted = await _delete_namespace(migrated_db, bare["purging"], bare["other_purging"])

    assert deleted == 0


async def test_owner_cannot_delete_namespace_without_context(
    migrated_db: DbUrls, bare: dict[str, uuid.UUID]
) -> None:
    async with owner_engine(migrated_db) as eng, eng.begin() as conn:
        result = await conn.execute(
            text("DELETE FROM namespace WHERE id = :i"), {"i": bare["purging"]}
        )

    assert result.rowcount == 0


async def test_app_role_has_no_delete_on_namespace(
    app_db: Database, bare: dict[str, uuid.UUID]
) -> None:
    with pytest.raises(DBAPIError, match="permission denied"):
        async with app_db.unit_of_work(RlsContext(namespace_id=bare["purging"])) as session:
            await session.execute(
                text("DELETE FROM namespace WHERE id = :i"), {"i": bare["purging"]}
            )


async def test_app_role_has_no_delete_policy_or_grant_on_namespace(migrated_db: DbUrls) -> None:
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        row = (
            await conn.execute(
                text(
                    "SELECT has_table_privilege('qumind_app', 'namespace', 'DELETE'), "
                    "(SELECT count(*) FROM pg_policies WHERE tablename = 'namespace' "
                    " AND policyname = 'namespace_purge_delete' "
                    " AND roles = '{qumind_owner}'::name[] AND cmd = 'DELETE')"
                )
            )
        ).one()

    assert tuple(row) == (False, 1)


@pytest.mark.parametrize("table", _PURGE_TABLES)
async def test_owner_purge_deletes_only_own_rows_in_each_table(
    migrated_db: DbUrls, world: dict[str, uuid.UUID], table: str
) -> None:
    async with owner_engine(migrated_db) as eng, eng.begin() as conn:
        await _set_ns(conn, world["ns_a"])
        # Children first, as purge does; names are module constants, never input.
        deleted = 0
        for name in _PURGE_TABLES[: _PURGE_TABLES.index(table) + 1]:
            deleted = (await conn.execute(text(f"DELETE FROM {name}"))).rowcount  # noqa: S608

    assert deleted >= 1
    assert await _count(migrated_db, world["ns_a"], table) == 0
    assert await _count(migrated_db, world["ns_b"], table) >= 1


async def test_full_purge_sequence_removes_namespace_with_children(
    migrated_db: DbUrls, world: dict[str, uuid.UUID]
) -> None:
    async with owner_engine(migrated_db) as eng:
        await set_namespace_status(eng, world["app"], world["ns_a"], "purging")
    async with owner_engine(migrated_db) as eng, eng.begin() as conn:
        await _set_ns(conn, world["ns_a"])
        for table in _PURGE_TABLES:
            await conn.execute(text(f"DELETE FROM {table}"))  # noqa: S608
        result = await conn.execute(
            text("DELETE FROM namespace WHERE id = :i"), {"i": world["ns_a"]}
        )

    assert result.rowcount == 1
    assert await _count(migrated_db, world["ns_b"], "chunk") == 1


async def _policy_count(urls: DbUrls) -> int:
    async with owner_engine(urls) as eng, eng.connect() as conn:
        return int(
            (
                await conn.execute(
                    text(
                        "SELECT count(*) FROM pg_policies "
                        "WHERE policyname = 'namespace_purge_delete'"
                    )
                )
            ).scalar_one()
        )


async def test_purge_policy_migration_up_down_up(migrated_db: DbUrls) -> None:
    await asyncio.to_thread(downgrade_base, migrated_db.owner, "0008")
    assert await _policy_count(migrated_db) == 0

    await asyncio.to_thread(upgrade_head, migrated_db.owner)
    await asyncio.to_thread(downgrade_base, migrated_db.owner)
    await asyncio.to_thread(upgrade_head, migrated_db.owner)

    assert await _policy_count(migrated_db) == 1
