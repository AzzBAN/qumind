"""Migration 0008: job, webhook_delivery, usage_event.job_id FK (spec §6.3, D17, D20, A6)."""

import asyncio
import uuid
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, IntegrityError

from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from tests.integration.seeding import (
    owner_engine,
    seed_client_app,
    seed_job,
    seed_namespace,
)
from tests.support.postgres import DbUrls, downgrade_base, upgrade_head

pytestmark = pytest.mark.integration

_INSERT_JOB = text(
    "INSERT INTO job (namespace_id, client_app_id, pipeline, idempotency_key, "
    "request_fingerprint, status, input) "
    "VALUES (:ns, :app, 'echo', :key, 'fp', :status, '{}'::jsonb) RETURNING id"
)
_INSERT_DELIVERY = text(
    "INSERT INTO webhook_delivery (namespace_id, job_id, status) "
    "VALUES (:ns, :job, :status) RETURNING id"
)
_INSERT_USAGE = text(
    "INSERT INTO usage_event (namespace_id, source, job_id, job_attempt, role, model, "
    "input_tokens, output_tokens, duration_ms, cost_micros, currency, outcome, "
    "has_server_usage) "
    "VALUES (:ns, 'job', :job, 1, 'generator', 'm', 1, 2, 3, 4, 'USD', 'succeeded', true)"
)
_FUNCTIONS = (
    "sweep_due_storage_deletions",
    "sweep_stale_pending_documents",
    "sweep_expired_pending_fetches",
    "sweep_stale_queued_jobs",
    "sweep_due_webhook_deliveries",
)


@pytest.fixture
async def world(migrated_db: DbUrls) -> dict[str, uuid.UUID]:
    async with owner_engine(migrated_db) as eng:
        app = await seed_client_app(eng, "a")
        other_app = await seed_client_app(eng, "b")
        return {
            "app": app,
            "other_app": other_app,
            "ns_a": await seed_namespace(eng, app, "a"),
            "ns_b": await seed_namespace(eng, app, "b"),
            "ns_c": await seed_namespace(eng, other_app, "c"),
        }


async def _owner_delete(urls: DbUrls, ns: uuid.UUID, table: str, row_id: uuid.UUID) -> int:
    """DELETE one row as qumind_owner under a namespace context (FORCE RLS still applies)."""
    async with owner_engine(urls) as eng, eng.begin() as conn:
        await conn.execute(text("SELECT set_config('app.namespace_id', :n, true)"), {"n": str(ns)})
        # table is a test-controlled literal, never input
        result = await conn.execute(text(f"DELETE FROM {table} WHERE id = :i"), {"i": row_id})  # noqa: S608
        return int(result.rowcount)


async def _insert_job(
    app_db: Database,
    ns: uuid.UUID,
    app: uuid.UUID,
    key: str = "k",
    status: str = "queued",
) -> uuid.UUID:
    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        return (
            await session.execute(_INSERT_JOB, {"ns": ns, "app": app, "key": key, "status": status})
        ).scalar_one()


_FOUR_TABLES = ("namespace", "storage_deletion", "document", "document_file")
_ARTIFACTS_SQL = text(
    "SELECT "
    "(SELECT count(*) FROM pg_policies WHERE policyname = 'sweeper_read' "
    " AND tablename = ANY(:tables)), "
    "(SELECT count(*) FROM pg_attribute a WHERE a.attnum > 0 AND NOT a.attisdropped "
    " AND a.attrelid = ANY(SELECT to_regclass(t) FROM unnest(CAST(:tables AS text[])) t) "
    " AND has_column_privilege('qumind_sweeper', a.attrelid, a.attname, 'SELECT')), "
    "(SELECT count(*) FROM pg_constraint WHERE conname IN "
    " ('uq_namespace_client_app_id_id', 'fk_usage_event_namespace_id_job')), "
    "(to_regclass('public.ix_document_file_stale_fetch') IS NOT NULL)::int "
    "+ (to_regclass('public.ix_document_updated_at_pending') IS NOT NULL)::int "
    "+ (to_regclass('public.ix_job_started_at_running') IS NOT NULL)::int"
)


async def _artifacts(urls: DbUrls) -> tuple[int, ...]:
    async with owner_engine(urls) as eng, eng.connect() as conn:
        row = (await conn.execute(_ARTIFACTS_SQL, {"tables": list(_FOUR_TABLES)})).one()
    return tuple(row)


async def test_jobs_migration_up_down_up(migrated_db: DbUrls) -> None:
    await asyncio.to_thread(downgrade_base, migrated_db.owner, "0007")
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        gone = (
            await conn.execute(
                text(
                    "SELECT to_regclass('public.job'), to_regclass('public.webhook_delivery'), "
                    "(SELECT count(*) FROM pg_proc WHERE proname LIKE 'sweep\\_%')"
                )
            )
        ).one()
    assert tuple(gone) == (None, None, 0)
    # policies, sweeper column grants, constraints, indexes: all gone after downgrade
    assert await _artifacts(migrated_db) == (0, 0, 0, 0)

    await asyncio.to_thread(upgrade_head, migrated_db.owner)
    await asyncio.to_thread(downgrade_base, migrated_db.owner)
    await asyncio.to_thread(upgrade_head, migrated_db.owner)

    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        back = (
            await conn.execute(
                text("SELECT to_regclass('public.job'), to_regclass('public.webhook_delivery')")
            )
        ).one()
    assert tuple(back) == ("job", "webhook_delivery")
    # 4 policies; 2+3+5+7 granted columns; 2 constraints; 3 indexes (incl. job running lease)
    assert await _artifacts(migrated_db) == (4, 17, 2, 3)


@pytest.mark.parametrize("table", ["job", "webhook_delivery"])
async def test_rls_is_enabled_and_forced(migrated_db: DbUrls, table: str) -> None:
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        flags = (
            await conn.execute(
                text("SELECT relrowsecurity, relforcerowsecurity FROM pg_class WHERE relname = :t"),
                {"t": table},
            )
        ).one()
    assert tuple(flags) == (True, True)


async def test_job_and_delivery_rls_isolation(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    job_a = await _insert_job(app_db, world["ns_a"], world["app"], "a")
    job_b = await _insert_job(app_db, world["ns_b"], world["app"], "b")
    for ns, job in ((world["ns_a"], job_a), (world["ns_b"], job_b)):
        async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
            await session.execute(_INSERT_DELIVERY, {"ns": ns, "job": job, "status": "pending"})
    count_job, count_delivery = (
        text("SELECT count(*) FROM job"),
        text("SELECT count(*) FROM webhook_delivery"),
    )

    seen: list[tuple[int, int]] = []
    for ns in (world["ns_a"], world["ns_b"]):
        async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
            seen.append(
                (
                    (await session.execute(count_job)).scalar_one(),
                    (await session.execute(count_delivery)).scalar_one(),
                )
            )
    async with app_db.engine.connect() as conn:
        unset = (
            (await conn.execute(count_job)).scalar_one(),
            (await conn.execute(count_delivery)).scalar_one(),
        )

    assert (seen, unset) == ([(1, 1), (1, 1)], (0, 0))


async def test_namespace_a_cannot_update_namespace_b_job(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    job_b = await _insert_job(app_db, world["ns_b"], world["app"], "b")

    async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_a"])) as session:
        updated = (
            await session.execute(
                text("UPDATE job SET status = 'failed' WHERE id = :i"), {"i": job_b}
            )
        ).rowcount
    async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_b"])) as session:
        status = (
            await session.execute(text("SELECT status FROM job WHERE id = :i"), {"i": job_b})
        ).scalar_one()

    assert (updated, status) == (0, "queued")


async def test_namespace_a_cannot_delete_namespace_b_job_as_owner(
    migrated_db: DbUrls, app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    # The app role has no DELETE; the privileged role (purge) is still bound by FORCE RLS.
    job_b = await _insert_job(app_db, world["ns_b"], world["app"], "b")

    deleted = await _owner_delete(migrated_db, world["ns_a"], "job", job_b)
    left = await _owner_delete(migrated_db, world["ns_b"], "job", job_b)

    assert (deleted, left) == (0, 1)


async def test_namespace_a_cannot_delete_namespace_b_delivery_as_owner(
    migrated_db: DbUrls, app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    job_b = await _insert_job(app_db, world["ns_b"], world["app"], "b")
    async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_b"])) as session:
        delivery = (
            await session.execute(
                _INSERT_DELIVERY, {"ns": world["ns_b"], "job": job_b, "status": "pending"}
            )
        ).scalar_one()

    deleted = await _owner_delete(migrated_db, world["ns_a"], "webhook_delivery", delivery)
    left = await _owner_delete(migrated_db, world["ns_b"], "webhook_delivery", delivery)

    assert (deleted, left) == (0, 1)


async def test_namespace_a_cannot_update_namespace_b_delivery(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    job_b = await _insert_job(app_db, world["ns_b"], world["app"], "b")
    async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_b"])) as session:
        delivery = (
            await session.execute(
                _INSERT_DELIVERY, {"ns": world["ns_b"], "job": job_b, "status": "pending"}
            )
        ).scalar_one()

    async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_a"])) as session:
        updated = (
            await session.execute(
                text("UPDATE webhook_delivery SET status = 'failed' WHERE id = :i"), {"i": delivery}
            )
        ).rowcount

    assert updated == 0


@pytest.mark.parametrize("table", ["job", "webhook_delivery"])
async def test_app_role_cannot_delete_job_or_delivery_rows(migrated_db: DbUrls, table: str) -> None:
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        can_delete = (
            await conn.execute(
                text("SELECT has_table_privilege('qumind_app', :t, 'DELETE')"), {"t": table}
            )
        ).scalar_one()
    assert can_delete is False


async def test_app_role_delete_on_job_is_denied(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    job = await _insert_job(app_db, world["ns_a"], world["app"])

    with pytest.raises(DBAPIError, match="permission denied"):
        async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_a"])) as session:
            await session.execute(text("DELETE FROM job WHERE id = :i"), {"i": job})


@pytest.mark.parametrize(
    ("table", "allowed"),
    [
        (
            "job",
            {"status", "output", "error", "attempts", "started_at", "finished_at", "updated_at"},
        ),
        (
            "webhook_delivery",
            {"attempt", "status", "response_code", "next_attempt_at", "updated_at"},
        ),
    ],
)
async def test_app_role_update_is_limited_to_mutable_columns(
    migrated_db: DbUrls, table: str, allowed: set[str]
) -> None:
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    "SELECT attname, has_column_privilege('qumind_app', :t, attname, 'UPDATE') "
                    "FROM pg_attribute WHERE attrelid = to_regclass(:t) "
                    "AND attnum > 0 AND NOT attisdropped"
                ),
                {"t": table},
            )
        ).all()
    assert {name for name, can in rows if can} == allowed


async def test_app_role_cannot_update_immutable_job_column(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    job = await _insert_job(app_db, world["ns_a"], world["app"])

    with pytest.raises(DBAPIError, match="permission denied"):
        async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_a"])) as session:
            await session.execute(
                text("UPDATE job SET client_app_id = :c WHERE id = :i"),
                {"c": world["other_app"], "i": job},
            )


async def test_job_client_app_must_match_its_namespace_client_app(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    # ns_a belongs to "app"; "other_app" is a real client app but not ns_a's.
    with pytest.raises(IntegrityError):
        await _insert_job(app_db, world["ns_a"], world["other_app"], "mismatch")


async def test_job_insert_for_other_namespace_rejected_by_rls(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    with pytest.raises(DBAPIError):
        async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_a"])) as session:
            await session.execute(
                _INSERT_JOB,
                {"ns": world["ns_b"], "app": world["app"], "key": "x", "status": "queued"},
            )


async def test_idempotency_key_is_unique_per_client_app_across_namespaces(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    await _insert_job(app_db, world["ns_a"], world["app"], "same")

    with pytest.raises(IntegrityError):
        await _insert_job(app_db, world["ns_b"], world["app"], "same")
    # Another client app may reuse the key.
    await _insert_job(app_db, world["ns_c"], world["other_app"], "same")


@pytest.mark.parametrize("status", ["queued", "running", "succeeded", "failed", "cancelled"])
async def test_job_status_accepts_every_documented_value(
    app_db: Database, world: dict[str, uuid.UUID], status: str
) -> None:
    await _insert_job(app_db, world["ns_a"], world["app"], "k", status)


async def test_job_status_rejects_unknown_value(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    with pytest.raises(IntegrityError):
        await _insert_job(app_db, world["ns_a"], world["app"], "k", "paused")


async def test_webhook_delivery_status_rejects_unknown_value(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    job = await _insert_job(app_db, world["ns_a"], world["app"])
    with pytest.raises(IntegrityError):
        async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_a"])) as session:
            await session.execute(
                _INSERT_DELIVERY, {"ns": world["ns_a"], "job": job, "status": "weird"}
            )


async def test_webhook_delivery_cannot_point_at_other_namespace_job(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    job_b = await _insert_job(app_db, world["ns_b"], world["app"], "b")
    with pytest.raises(IntegrityError):
        async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_a"])) as session:
            await session.execute(
                _INSERT_DELIVERY, {"ns": world["ns_a"], "job": job_b, "status": "pending"}
            )


async def test_usage_event_job_fk_enforced(app_db: Database, world: dict[str, uuid.UUID]) -> None:
    ns = world["ns_a"]
    job = await _insert_job(app_db, ns, world["app"])

    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        await session.execute(_INSERT_USAGE, {"ns": ns, "job": job})
    with pytest.raises(IntegrityError):
        async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
            await session.execute(_INSERT_USAGE, {"ns": ns, "job": uuid.uuid4()})


async def test_usage_event_cannot_reference_other_namespace_job(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    job_b = await _insert_job(app_db, world["ns_b"], world["app"], "b")
    with pytest.raises(IntegrityError):
        async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_a"])) as session:
            await session.execute(_INSERT_USAGE, {"ns": world["ns_a"], "job": job_b})


async def test_job_with_usage_rows_cannot_be_deleted(
    migrated_db: DbUrls, app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]
    job = await _insert_job(app_db, ns, world["app"])
    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        await session.execute(_INSERT_USAGE, {"ns": ns, "job": job})

    with pytest.raises(IntegrityError):
        await _owner_delete(migrated_db, ns, "job", job)


async def test_deleting_a_job_removes_its_webhook_deliveries(
    migrated_db: DbUrls, app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]
    job = await _insert_job(app_db, ns, world["app"])
    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        await session.execute(_INSERT_DELIVERY, {"ns": ns, "job": job, "status": "pending"})
    async with owner_engine(migrated_db) as eng, eng.begin() as conn:
        await conn.execute(text("SELECT set_config('app.namespace_id', :n, true)"), {"n": str(ns)})
        await conn.execute(text("DELETE FROM job WHERE id = :i"), {"i": job})
        left = (await conn.execute(text("SELECT count(*) FROM webhook_delivery"))).scalar_one()
    assert left == 0


async def test_document_file_stale_fetch_partial_index_exists(migrated_db: DbUrls) -> None:
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        defs = (
            (
                await conn.execute(
                    text("SELECT indexdef FROM pg_indexes WHERE tablename = 'document_file'")
                )
            )
            .scalars()
            .all()
        )
    match = [d for d in defs if "(namespace_id, updated_at)" in d]
    assert len(match) == 1
    for fragment in ("status = 'pending'", "superseded_at IS NULL", "origin = 'fetch'"):
        assert fragment in match[0]


@pytest.mark.parametrize("function", _FUNCTIONS)
async def test_sweeper_function_is_owned_by_sweeper_with_pinned_search_path(
    migrated_db: DbUrls, function: str
) -> None:
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        row = (
            await conn.execute(
                text(
                    "SELECT prosecdef, proconfig, pg_get_userbyid(proowner), "
                    "has_function_privilege('public', oid, 'EXECUTE'), "
                    "has_function_privilege('qumind_app', oid, 'EXECUTE') "
                    "FROM pg_proc WHERE proname = :f"
                ),
                {"f": function},
            )
        ).one()
    secdef, config, owner, public_exec, app_exec = row
    assert secdef is True
    assert any(c.startswith("search_path=") for c in config or [])
    assert (owner, public_exec, app_exec) == ("qumind_sweeper", False, True)


async def test_security_definer_functions_are_exactly_the_five_sweepers(
    migrated_db: DbUrls,
) -> None:
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    "SELECT p.oid::regprocedure::text, pg_get_userbyid(p.proowner), "
                    "has_function_privilege('public', p.oid, 'EXECUTE') "
                    "FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace "
                    "WHERE p.prosecdef AND n.nspname = 'public'"
                )
            )
        ).all()
    assert {r[0].replace(" ", "") for r in rows} == {
        "sweep_due_storage_deletions(integer)",
        "sweep_stale_pending_documents(interval,interval,integer)",
        "sweep_expired_pending_fetches(interval,integer)",
        "sweep_stale_queued_jobs(interval,interval,integer)",
        "sweep_due_webhook_deliveries(integer)",
    }
    assert {r[1] for r in rows} == {"qumind_sweeper"}
    assert [r[2] for r in rows] == [False] * 5


_SWEEPER_COLUMNS = {
    "namespace": {"id", "status"},
    "storage_deletion": {"id", "namespace_id", "next_attempt_at"},
    "document": {"id", "namespace_id", "status", "content_hash", "updated_at"},
    "document_file": {
        "id",
        "namespace_id",
        "document_id",
        "status",
        "superseded_at",
        "origin",
        "updated_at",
    },
    "job": {"id", "namespace_id", "status", "started_at", "updated_at"},
    "webhook_delivery": {"id", "namespace_id", "status", "next_attempt_at"},
}


@pytest.mark.parametrize("table", sorted(_SWEEPER_COLUMNS))
async def test_sweeper_role_has_select_on_exactly_the_scanned_columns(
    migrated_db: DbUrls, table: str
) -> None:
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    "SELECT attname, has_column_privilege('qumind_sweeper', :t, attname, 'SELECT'),"
                    " has_column_privilege('qumind_sweeper', :t, attname, 'UPDATE') "
                    "FROM pg_attribute WHERE attrelid = to_regclass(:t) "
                    "AND attnum > 0 AND NOT attisdropped"
                ),
                {"t": table},
            )
        ).all()
    assert {name for name, can_select, _ in rows if can_select} == _SWEEPER_COLUMNS[table]
    assert not any(can_update for _, _, can_update in rows)


async def test_sweeper_read_policy_exists_only_for_the_sweeper_role(migrated_db: DbUrls) -> None:
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    "SELECT tablename, roles::text, cmd, qual FROM pg_policies "
                    "WHERE policyname = 'sweeper_read'"
                )
            )
        ).all()
    assert {r[0] for r in rows} == set(_SWEEPER_COLUMNS)
    assert {(r[1], r[2], r[3]) for r in rows} == {("{qumind_sweeper}", "SELECT", "true")}


async def test_owner_is_still_bound_by_rls_outside_the_sweepers(
    migrated_db: DbUrls, world: dict[str, uuid.UUID]
) -> None:
    async with owner_engine(migrated_db) as eng:
        await seed_job(eng, world["app"], world["ns_a"])
        async with eng.connect() as conn:
            seen: Any = (await conn.execute(text("SELECT count(*) FROM job"))).scalar_one()
    assert seen == 0
