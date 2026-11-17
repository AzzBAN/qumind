# ruff: noqa: S608  # test SQL interpolates module constants only, never input
"""SECURITY DEFINER sweeper functions of migration 0008 (plan B16, D18, D28, D29, C3)."""

import uuid
from collections.abc import Mapping
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from qumind.core.db.session import Database
from tests.integration.seeding import (
    owner_engine,
    seed_client_app,
    seed_job,
    seed_namespace,
    set_namespace_status,
)
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration

_OLD = "now() - interval '2 hours'"
_RECENT = "now() - interval '1 minute'"
_VERY_OLD = "now() - interval '3 days'"
_SCANNED_TABLES = (
    "namespace",
    "storage_deletion",
    "document",
    "document_file",
    "job",
    "webhook_delivery",
)


_SWEEP_JOBS = "SELECT * FROM sweep_stale_queued_jobs(interval '1 hour', interval '30 minutes', 100)"


async def _exec(
    eng: AsyncEngine, ns: uuid.UUID, sql: str, params: Mapping[str, Any] | None = None
) -> Any:
    async with eng.begin() as conn:
        await conn.execute(text("SELECT set_config('app.namespace_id', :n, true)"), {"n": str(ns)})
        return (await conn.execute(text(sql), dict(params or {}))).scalar_one_or_none()


async def _collection(eng: AsyncEngine, ns: uuid.UUID) -> uuid.UUID:
    return await _exec(
        eng,
        ns,
        "INSERT INTO collection (namespace_id, external_key) VALUES (:n, :k) RETURNING id",
        {"n": ns, "k": str(uuid.uuid4())},
    )


async def _document(
    eng: AsyncEngine,
    ns: uuid.UUID,
    collection: uuid.UUID,
    *,
    status: str = "pending",
    content_hash: str | None = "h",
    updated_at: str = _OLD,
) -> uuid.UUID:
    return await _exec(
        eng,
        ns,
        "INSERT INTO document (namespace_id, collection_id, external_key, status, content_hash, "
        f"updated_at) VALUES (:n, :c, :k, :s, :h, {updated_at}) RETURNING id",
        {"n": ns, "c": collection, "k": str(uuid.uuid4()), "s": status, "h": content_hash},
    )


async def _fetch_file(
    eng: AsyncEngine,
    ns: uuid.UUID,
    document: uuid.UUID,
    *,
    status: str = "pending",
    superseded: bool = False,
    updated_at: str = _OLD,
) -> uuid.UUID:
    stored = "'text/plain', 1, 'h'" if status == "stored" else "NULL, NULL, NULL"
    return await _exec(
        eng,
        ns,
        "INSERT INTO document_file (namespace_id, document_id, origin, storage_key, source_url, "
        "status, mime_type, size_bytes, content_hash, superseded_at, updated_at) "
        "VALUES (:n, :d, 'fetch', :k, 'https://example.com/a', :s, "
        f"{stored}, {'now()' if superseded else 'NULL'}, {updated_at}) RETURNING id",
        {"n": ns, "d": document, "k": str(uuid.uuid4()), "s": status},
    )


async def _call(app_db: Database, sql: str) -> list[Any]:
    # No RLS context at all: the functions must work cross-namespace for the runtime role.
    async with app_db.engine.connect() as conn:
        return list((await conn.execute(text(sql))).mappings().all())


@pytest.fixture
async def world(migrated_db: DbUrls) -> dict[str, uuid.UUID]:
    async with owner_engine(migrated_db) as eng:
        app = await seed_client_app(eng, "a")
        return {
            "app": app,
            "ns_a": await seed_namespace(eng, app, "a"),
            "ns_b": await seed_namespace(eng, app, "b"),
        }


async def test_sweeper_function_returns_only_ids_and_namespace_ids(
    migrated_db: DbUrls, app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns_a, ns_b = world["ns_a"], world["ns_b"]
    async with owner_engine(migrated_db) as eng:
        sd_a = await _exec(
            eng,
            ns_a,
            "INSERT INTO storage_deletion (namespace_id, storage_prefix, next_attempt_at) "
            f"VALUES (:n, 'p/a', {_OLD}) RETURNING id",
            {"n": ns_a},
        )
        sd_b = await _exec(
            eng,
            ns_b,
            "INSERT INTO storage_deletion (namespace_id, storage_prefix, next_attempt_at) "
            f"VALUES (:n, 'p/b', {_OLD}) RETURNING id",
            {"n": ns_b},
        )
        job_a = await seed_job(eng, world["app"], ns_a)
        doc_b = await _document(eng, ns_b, await _collection(eng, ns_b))
        delivery = await _exec(
            eng,
            ns_a,
            "INSERT INTO webhook_delivery (namespace_id, job_id, status, next_attempt_at) "
            f"VALUES (:n, :j, 'pending', {_OLD}) RETURNING id",
            {"n": ns_a, "j": job_a},
        )
        await _exec(
            eng,
            ns_a,
            f"UPDATE job SET updated_at = {_OLD} WHERE id = :j RETURNING id",
            {"j": job_a},
        )

    calls = {
        "sweep_due_storage_deletions(100)": {sd_a, sd_b},
        "sweep_stale_pending_documents(interval '1 hour', interval '2 days', 100)": {doc_b},
        "sweep_stale_queued_jobs(interval '1 hour', interval '1 hour', 100)": {job_a},
        "sweep_due_webhook_deliveries(100)": {delivery},
    }
    for call, expected_ids in calls.items():
        rows = await _call(app_db, f"SELECT * FROM {call}")
        assert all(list(r.keys()) == ["id", "namespace_id"] for r in rows), call
        assert {r["id"] for r in rows} == expected_ids, call
    storage_rows = await _call(app_db, "SELECT * FROM sweep_due_storage_deletions(100)")
    assert {(r["id"], r["namespace_id"]) for r in storage_rows} == {(sd_a, ns_a), (sd_b, ns_b)}


async def test_due_storage_deletions_skip_future_and_purging(
    migrated_db: DbUrls, app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns_a, ns_b = world["ns_a"], world["ns_b"]
    async with owner_engine(migrated_db) as eng:
        due = await _exec(
            eng,
            ns_a,
            "INSERT INTO storage_deletion (namespace_id, storage_prefix, next_attempt_at) "
            f"VALUES (:n, 'p/due', {_OLD}) RETURNING id",
            {"n": ns_a},
        )
        await _exec(
            eng,
            ns_a,
            "INSERT INTO storage_deletion (namespace_id, storage_prefix, next_attempt_at) "
            "VALUES (:n, 'p/later', now() + interval '1 hour') RETURNING id",
            {"n": ns_a},
        )
        await _exec(
            eng,
            ns_b,
            "INSERT INTO storage_deletion (namespace_id, storage_prefix, next_attempt_at) "
            f"VALUES (:n, 'p/purging', {_OLD}) RETURNING id",
            {"n": ns_b},
        )
        await set_namespace_status(eng, world["app"], ns_b, "purging")

    rows = await _call(app_db, "SELECT * FROM sweep_due_storage_deletions(100)")

    assert [r["id"] for r in rows] == [due]


async def test_stale_pending_documents_function_skips_recent_and_purging(
    migrated_db: DbUrls, app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns_a, ns_b = world["ns_a"], world["ns_b"]
    async with owner_engine(migrated_db) as eng:
        col_a, col_b = await _collection(eng, ns_a), await _collection(eng, ns_b)
        stale = await _document(eng, ns_a, col_a)
        await _document(eng, ns_a, col_a, updated_at=_RECENT)
        await _document(eng, ns_a, col_a, status="indexed")
        await _document(eng, ns_a, col_a, status="failed")
        await _document(eng, ns_b, col_b)  # stale, but ns_b is purging below
        await set_namespace_status(eng, world["app"], ns_b, "purging")

    rows = await _call(
        app_db,
        "SELECT * FROM sweep_stale_pending_documents(interval '1 hour', interval '2 days', 100)",
    )

    assert [(r["id"], r["namespace_id"]) for r in rows] == [(stale, ns_a)]


async def test_stale_pending_documents_function_only_returns_documents_with_work(
    migrated_db: DbUrls, app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]
    async with owner_engine(migrated_db) as eng:
        col = await _collection(eng, ns)
        with_hash = await _document(eng, ns, col)
        no_content = await _document(eng, ns, col, content_hash=None)
        pending_fetch = await _document(eng, ns, col, content_hash=None)
        await _fetch_file(eng, ns, pending_fetch)
        failed_fetch = await _document(eng, ns, col, content_hash=None)
        await _fetch_file(eng, ns, failed_fetch, status="failed")
        superseded_fetch = await _document(eng, ns, col, content_hash=None)
        await _fetch_file(eng, ns, superseded_fetch, superseded=True)
        recent_fetch = await _document(eng, ns, col, content_hash=None)
        await _fetch_file(eng, ns, recent_fetch, updated_at=_RECENT)
        expired_fetch = await _document(eng, ns, col, content_hash=None)
        await _fetch_file(eng, ns, expired_fetch, updated_at=_VERY_OLD)

    rows = await _call(
        app_db,
        "SELECT * FROM sweep_stale_pending_documents(interval '1 hour', interval '2 days', 100)",
    )

    returned = {r["id"] for r in rows}
    assert returned == {with_hash, pending_fetch}
    assert no_content not in returned


async def test_expired_pending_fetches_function_returns_old_current_pending_files(
    migrated_db: DbUrls, app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns_a, ns_b = world["ns_a"], world["ns_b"]
    async with owner_engine(migrated_db) as eng:
        col = await _collection(eng, ns_a)
        expired_doc = await _document(eng, ns_a, col, content_hash=None)
        expired = await _fetch_file(eng, ns_a, expired_doc, updated_at=_VERY_OLD)
        young_doc = await _document(eng, ns_a, col, content_hash=None)
        await _fetch_file(eng, ns_a, young_doc)
        failed_doc = await _document(eng, ns_a, col, content_hash=None)
        await _fetch_file(eng, ns_a, failed_doc, status="failed", updated_at=_VERY_OLD)
        purging_doc = await _document(eng, ns_b, await _collection(eng, ns_b), content_hash=None)
        await _fetch_file(eng, ns_b, purging_doc, updated_at=_VERY_OLD)
        await set_namespace_status(eng, world["app"], ns_b, "purging")

    rows = await _call(
        app_db, "SELECT * FROM sweep_expired_pending_fetches(interval '2 days', 100)"
    )

    assert [(r["id"], r["namespace_id"]) for r in rows] == [(expired, ns_a)]


async def test_stale_queued_jobs_skip_running_recent_and_purging(
    migrated_db: DbUrls, app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns_a, ns_b = world["ns_a"], world["ns_b"]
    async with owner_engine(migrated_db) as eng:
        stale = await seed_job(eng, world["app"], ns_a)
        running = await seed_job(eng, world["app"], ns_a, status="running")
        await seed_job(eng, world["app"], ns_a)  # recent
        purging = await seed_job(eng, world["app"], ns_b)
        for job, ns in ((stale, ns_a), (running, ns_a), (purging, ns_b)):
            await _exec(
                eng,
                ns,
                f"UPDATE job SET updated_at = {_OLD} WHERE id = :j RETURNING id",
                {"j": job},
            )
        await set_namespace_status(eng, world["app"], ns_b, "purging")

    rows = await _call(
        app_db, "SELECT * FROM sweep_stale_queued_jobs(interval '1 hour', interval '1 hour', 100)"
    )

    assert [(r["id"], r["namespace_id"]) for r in rows] == [(stale, ns_a)]


async def test_stale_running_job_past_lease_is_returned(
    migrated_db: DbUrls, app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns_a = world["ns_a"]
    async with owner_engine(migrated_db) as eng:
        crashed = await seed_job(eng, world["app"], ns_a, status="running")
        await _exec(
            eng,
            ns_a,
            f"UPDATE job SET started_at = {_OLD} WHERE id = :j RETURNING id",
            {"j": crashed},
        )

    rows = await _call(app_db, _SWEEP_JOBS)

    assert [(r["id"], r["namespace_id"]) for r in rows] == [(crashed, ns_a)]


async def test_running_job_within_lease_is_not_returned(
    migrated_db: DbUrls, app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns_a = world["ns_a"]
    async with owner_engine(migrated_db) as eng:
        live = await seed_job(eng, world["app"], ns_a, status="running")
        await _exec(
            eng,
            ns_a,
            "UPDATE job SET started_at = now() - interval '5 minutes' WHERE id = :j RETURNING id",
            {"j": live},
        )

    rows = await _call(app_db, _SWEEP_JOBS)

    assert rows == []


async def test_stale_running_job_in_purging_namespace_is_not_returned(
    migrated_db: DbUrls, app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns_b = world["ns_b"]
    async with owner_engine(migrated_db) as eng:
        job = await seed_job(eng, world["app"], ns_b, status="running")
        await _exec(
            eng, ns_b, f"UPDATE job SET started_at = {_OLD} WHERE id = :j RETURNING id", {"j": job}
        )
        await set_namespace_status(eng, world["app"], ns_b, "purging")

    rows = await _call(app_db, _SWEEP_JOBS)

    assert rows == []


async def test_due_webhook_deliveries_skip_future_done_and_purging(
    migrated_db: DbUrls, app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns_a, ns_b = world["ns_a"], world["ns_b"]
    insert = (
        "INSERT INTO webhook_delivery (namespace_id, job_id, status, next_attempt_at) "
        "VALUES (:n, :j, :s, {when}) RETURNING id"
    )
    async with owner_engine(migrated_db) as eng:
        job_a = await seed_job(eng, world["app"], ns_a)
        job_b = await seed_job(eng, world["app"], ns_b)
        due = await _exec(
            eng, ns_a, insert.format(when=_OLD), {"n": ns_a, "j": job_a, "s": "pending"}
        )
        await _exec(
            eng,
            ns_a,
            insert.format(when="now() + interval '1 hour'"),
            {"n": ns_a, "j": job_a, "s": "pending"},
        )
        await _exec(eng, ns_a, insert.format(when=_OLD), {"n": ns_a, "j": job_a, "s": "succeeded"})
        await _exec(eng, ns_b, insert.format(when=_OLD), {"n": ns_b, "j": job_b, "s": "pending"})
        await set_namespace_status(eng, world["app"], ns_b, "purging")

    rows = await _call(app_db, "SELECT * FROM sweep_due_webhook_deliveries(100)")

    assert [(r["id"], r["namespace_id"]) for r in rows] == [(due, ns_a)]


async def test_sweeper_functions_honour_the_limit(
    migrated_db: DbUrls, app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]
    async with owner_engine(migrated_db) as eng:
        for i in range(3):
            await _exec(
                eng,
                ns,
                "INSERT INTO storage_deletion (namespace_id, storage_prefix, next_attempt_at) "
                f"VALUES (:n, :p, {_OLD}) RETURNING id",
                {"n": ns, "p": f"p/{i}"},
            )

    rows = await _call(app_db, "SELECT * FROM sweep_due_storage_deletions(2)")

    assert len(rows) == 2


async def test_sweeper_read_policy_invisible_to_app_and_owner_sessions(
    migrated_db: DbUrls, app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]
    async with owner_engine(migrated_db) as eng:
        job = await seed_job(eng, world["app"], ns)
        col = await _collection(eng, ns)
        doc = await _document(eng, ns, col)
        await _fetch_file(eng, ns, doc)
        await _exec(
            eng,
            ns,
            "INSERT INTO storage_deletion (namespace_id, storage_prefix) VALUES (:n, 'p') "
            "RETURNING id",
            {"n": ns},
        )
        await _exec(
            eng,
            ns,
            "INSERT INTO webhook_delivery (namespace_id, job_id) VALUES (:n, :j) RETURNING id",
            {"n": ns, "j": job},
        )

        async def visible(conn: Any) -> dict[str, int]:
            return {
                t: (await conn.execute(text(f"SELECT count(*) FROM {t}"))).scalar_one()
                for t in _SCANNED_TABLES
            }

        async with eng.connect() as conn:
            owner_seen = await visible(conn)
    async with app_db.engine.connect() as conn:
        app_seen = await visible(conn)

    zero = dict.fromkeys(_SCANNED_TABLES, 0)
    assert (app_seen, owner_seen) == (zero, zero)


async def test_sweeper_limit_is_clamped_to_non_negative(
    migrated_db: DbUrls, app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]
    async with owner_engine(migrated_db) as eng:
        await _exec(
            eng,
            ns,
            "INSERT INTO storage_deletion (namespace_id, storage_prefix, next_attempt_at) "
            f"VALUES (:n, 'p', {_OLD}) RETURNING id",
            {"n": ns},
        )

    rows = await _call(app_db, "SELECT * FROM sweep_due_storage_deletions(-5)")

    assert rows == []
