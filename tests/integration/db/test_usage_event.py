import asyncio
import re
import uuid
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, IntegrityError, ProgrammingError
from sqlalchemy.ext.asyncio import AsyncEngine

from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.metering.models import UsageSource
from qumind.core.usage_types import AttemptOutcome
from tests.integration.seeding import owner_engine, seed_client_app, seed_job, seed_namespace
from tests.support.postgres import DbUrls, downgrade_base, upgrade_head

pytestmark = pytest.mark.integration

INSERT = text(
    "INSERT INTO usage_event (namespace_id, source, job_id, job_attempt, document_id, "
    "document_key, collection_key, request_id, role, model, input_tokens, output_tokens, "
    "duration_ms, cost_micros, currency, outcome, has_server_usage, estimated_input_tokens) "
    "VALUES (:ns, :source, :job_id, :job_attempt, :document_id, "
    ":document_key, :collection_key, :request_id, 'generator', 'm', 1, 2, 3, 4, 'USD', "
    ":outcome, :has_server_usage, :estimated_input_tokens)"
)


def _job_row(ns: uuid.UUID, default_job_id: uuid.UUID, **over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "ns": ns,
        "source": "job",
        "job_id": default_job_id,
        "job_attempt": 1,
        "document_id": None,
        "document_key": None,
        "collection_key": None,
        "request_id": None,
        "outcome": "succeeded",
        "has_server_usage": True,
        "estimated_input_tokens": None,
    }
    return row | over


def _indexing_row(ns: uuid.UUID, **over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "ns": ns,
        "source": "indexing",
        "job_id": None,
        "job_attempt": None,
        "document_id": uuid.uuid4(),
        "document_key": "doc",
        "collection_key": "col",
        "request_id": None,
        "outcome": "succeeded",
        "has_server_usage": True,
        "estimated_input_tokens": None,
    }
    return row | over


def _request_row(ns: uuid.UUID, **over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "ns": ns,
        "source": "request",
        "job_id": None,
        "job_attempt": None,
        "document_id": None,
        "document_key": None,
        "collection_key": None,
        "request_id": uuid.uuid4(),
        "outcome": "succeeded",
        "has_server_usage": True,
        "estimated_input_tokens": None,
    }
    return row | over


@pytest.fixture
async def world(migrated_db: DbUrls) -> dict[str, uuid.UUID]:
    async with owner_engine(migrated_db) as eng:
        app = await seed_client_app(eng, "a")
        ns_a = await seed_namespace(eng, app, "a")
        ns_b = await seed_namespace(eng, app, "b")
        return {
            "ns_a": ns_a,
            "ns_b": ns_b,
            "job_a": await seed_job(eng, app, ns_a),
            "job_b": await seed_job(eng, app, ns_b),
        }


async def _insert(app_db: Database, ns: uuid.UUID, row: dict[str, Any]) -> None:
    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        await session.execute(INSERT, row)


async def test_usage_event_up_down_up(migrated_db: DbUrls) -> None:
    await asyncio.to_thread(downgrade_base, migrated_db.owner)
    await asyncio.to_thread(upgrade_head, migrated_db.owner)
    await asyncio.to_thread(downgrade_base, migrated_db.owner)
    await asyncio.to_thread(upgrade_head, migrated_db.owner)

    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        found = (await conn.execute(text("SELECT to_regclass('public.usage_event')"))).scalar_one()
    assert found == "usage_event"


async def test_usage_event_rls_isolation(app_db: Database, world: dict[str, uuid.UUID]) -> None:
    await _insert(app_db, world["ns_a"], _job_row(world["ns_a"], world["job_a"]))
    await _insert(app_db, world["ns_b"], _indexing_row(world["ns_b"]))
    count = text("SELECT count(*) FROM usage_event")

    async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_a"])) as session:
        seen_a = (await session.execute(count)).scalar_one()
    async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_b"])) as session:
        seen_b = (await session.execute(count)).scalar_one()
    async with app_db.engine.connect() as conn:
        seen_unset = (await conn.execute(count)).scalar_one()

    assert (seen_a, seen_b, seen_unset) == (1, 1, 0)


async def test_insert_for_other_namespace_rejected_by_rls(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    with pytest.raises(DBAPIError):
        await _insert(app_db, world["ns_a"], _job_row(world["ns_b"], world["job_b"]))


async def test_app_role_cannot_update_or_delete_usage_events(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    await _insert(app_db, world["ns_a"], _job_row(world["ns_a"], world["job_a"]))

    for sql in ("UPDATE usage_event SET cost_micros = 0", "DELETE FROM usage_event"):
        with pytest.raises(ProgrammingError):
            async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_a"])) as session:
                await session.execute(text(sql))


async def test_cost_column_is_bigint(migrated_db: DbUrls) -> None:
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        data_type = (
            await conn.execute(
                text(
                    "SELECT data_type FROM information_schema.columns "
                    "WHERE table_name = 'usage_event' AND column_name = 'cost_micros'"
                )
            )
        ).scalar_one()
    assert data_type == "bigint"


async def test_valid_job_and_indexing_rows_accepted(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]
    await _insert(app_db, ns, _job_row(ns, world["job_a"]))
    await _insert(app_db, ns, _indexing_row(ns))


@pytest.mark.parametrize(
    ("kind", "override"),
    [
        ("job", {"document_id": uuid.uuid4()}),  # job row with document_id
        ("job", {"collection_key": "col"}),  # job row with collection_key
        ("job", {"document_key": "doc"}),
        ("job", {"job_id": None}),
        ("job", {"job_attempt": None}),
        ("indexing", {"document_key": None}),  # indexing row without document_key
        ("indexing", {"collection_key": None}),  # indexing row without collection_key
        ("indexing", {"document_id": None}),
        ("indexing", {"job_id": uuid.uuid4()}),
        ("indexing", {"job_attempt": 1}),
        ("job", {"source": "other"}),
    ],
    ids=[
        "test_check_rejects_job_row_with_document_id",
        "test_check_rejects_job_row_with_collection_key",
        "job_with_document_key",
        "job_without_job_id",
        "job_without_job_attempt",
        "test_check_rejects_indexing_row_without_document_key",
        "test_check_rejects_indexing_row_without_collection_key",
        "indexing_without_document_id",
        "indexing_with_job_id",
        "indexing_with_job_attempt",
        "unknown_source",
    ],
)
async def test_check_rejects_inconsistent_rows(
    app_db: Database, world: dict[str, uuid.UUID], kind: str, override: dict[str, Any]
) -> None:
    ns = world["ns_a"]
    row = (
        _job_row(ns, world["job_a"], **override) if kind == "job" else _indexing_row(ns, **override)
    )

    with pytest.raises(IntegrityError):
        await _insert(app_db, ns, row)


async def test_document_id_has_no_foreign_key(migrated_db: DbUrls) -> None:
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        fks = (
            (
                await conn.execute(
                    text(
                        "SELECT a.attname FROM pg_constraint c "
                        "JOIN pg_attribute a ON a.attrelid = c.conrelid "
                        "AND a.attnum = ANY(c.conkey) "
                        "WHERE c.conrelid = 'usage_event'::regclass AND c.contype = 'f' "
                        "ORDER BY a.attname"
                    )
                )
            )
            .scalars()
            .all()
        )
    # namespace_id, plus job_id in the composite (namespace_id, job_id) FK from migration 0008.
    assert fks == ["job_id", "namespace_id", "namespace_id"]


async def _owner_delete_namespace(eng: AsyncEngine, ns: uuid.UUID) -> None:
    # Migration 0002 defines no DELETE policy on namespace, so under FORCE RLS even the owner
    # deletes zero rows. Add one transaction-locally (DDL is transactional) to reach the FK.
    async with eng.begin() as conn:
        await conn.execute(text("CREATE POLICY tmp_purge ON namespace FOR DELETE USING (true)"))
        await conn.execute(
            text("SELECT set_config('app.namespace_id', :ns, true)"), {"ns": str(ns)}
        )
        await conn.execute(text("DELETE FROM namespace WHERE id = :ns"), {"ns": ns})
        await conn.execute(text("DROP POLICY tmp_purge ON namespace"))


async def test_namespace_delete_blocked_while_usage_rows_exist(
    migrated_db: DbUrls, app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]
    await _insert(app_db, ns, _job_row(ns, world["job_a"]))

    async with owner_engine(migrated_db) as eng:
        with pytest.raises(IntegrityError):
            await _owner_delete_namespace(eng, ns)

        async with eng.begin() as conn:
            await conn.execute(
                text("SELECT set_config('app.namespace_id', :ns, true)"), {"ns": str(ns)}
            )
            await conn.execute(text("DELETE FROM usage_event"))
            await conn.execute(text("DELETE FROM job"))
        await _owner_delete_namespace(eng, ns)
        async with eng.begin() as conn:
            await conn.execute(
                text("SELECT set_config('app.namespace_id', :ns, true)"), {"ns": str(ns)}
            )
            remaining = (
                await conn.execute(
                    text("SELECT count(*) FROM namespace WHERE id = :ns"), {"ns": ns}
                )
            ).scalar_one()
    assert remaining == 0


@pytest.mark.parametrize(
    ("kind", "override"),
    [
        ("job", {"job_attempt": 0}),
        ("job", {"job_attempt": -1}),
        ("indexing", {"document_key": ""}),
        ("indexing", {"collection_key": ""}),
    ],
    ids=["attempt_zero", "attempt_negative", "empty_document_key", "empty_collection_key"],
)
async def test_check_rejects_invalid_attempt_and_empty_keys(
    app_db: Database, world: dict[str, uuid.UUID], kind: str, override: dict[str, Any]
) -> None:
    ns = world["ns_a"]
    row = (
        _job_row(ns, world["job_a"], **override) if kind == "job" else _indexing_row(ns, **override)
    )

    with pytest.raises(IntegrityError):
        await _insert(app_db, ns, row)


@pytest.mark.parametrize(
    "column_override",
    [
        {"role": ""},
        {"model": ""},
        {"currency": "usd"},
        {"currency": "US"},
        {"currency": "USDX"},
        {"currency": ""},
    ],
    ids=[
        "empty_role",
        "empty_model",
        "lowercase_currency",
        "short_currency",
        "long_currency",
        "empty_currency",
    ],
)
async def test_check_rejects_invalid_text_columns(
    app_db: Database, world: dict[str, uuid.UUID], column_override: dict[str, str]
) -> None:
    ns = world["ns_a"]
    values = {"role": "generator", "model": "m", "currency": "USD"} | column_override
    stmt = text(
        "INSERT INTO usage_event (namespace_id, source, job_id, job_attempt, role, model, "
        "input_tokens, output_tokens, duration_ms, cost_micros, currency, outcome, "
        "has_server_usage) "
        "VALUES (:ns, 'job', :job_id, 1, :role, :model, 1, 2, 3, 4, :currency, "
        "'succeeded', true)"
    )

    with pytest.raises(IntegrityError):
        async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
            await session.execute(stmt, {"ns": ns, "job_id": uuid.uuid4()} | values)


@pytest.mark.parametrize("outcome", [o.value for o in AttemptOutcome])
async def test_every_attempt_outcome_is_accepted(
    app_db: Database, world: dict[str, uuid.UUID], outcome: str
) -> None:
    ns = world["ns_a"]

    await _insert(app_db, ns, _job_row(ns, world["job_a"], outcome=outcome))


async def test_outcome_check_matches_attempt_outcome_enum(migrated_db: DbUrls) -> None:
    query = text(
        "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
        "WHERE conname = 'ck_usage_event_outcome_valid'"
    )

    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        definition = (await conn.execute(query)).scalar_one()

    assert set(re.findall(r"'([a-z_]+)'", definition)) == {o.value for o in AttemptOutcome}


async def test_unknown_outcome_rejected(app_db: Database, world: dict[str, uuid.UUID]) -> None:
    ns = world["ns_a"]

    with pytest.raises(IntegrityError):
        await _insert(app_db, ns, _job_row(ns, world["job_a"], outcome="exploded"))


async def test_estimate_accepted_when_server_usage_absent(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]

    await _insert(
        app_db, ns, _job_row(ns, world["job_a"], has_server_usage=False, estimated_input_tokens=120)
    )


async def test_estimate_rejected_when_server_usage_present(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]

    with pytest.raises(IntegrityError):
        await _insert(
            app_db,
            ns,
            _job_row(ns, world["job_a"], has_server_usage=True, estimated_input_tokens=120),
        )


async def test_negative_estimate_rejected(app_db: Database, world: dict[str, uuid.UUID]) -> None:
    ns = world["ns_a"]

    with pytest.raises(IntegrityError):
        await _insert(
            app_db,
            ns,
            _job_row(ns, world["job_a"], has_server_usage=False, estimated_input_tokens=-1),
        )


@pytest.mark.parametrize("column", ["outcome", "has_server_usage"])
async def test_missing_required_attempt_columns_rejected(
    app_db: Database, world: dict[str, uuid.UUID], column: str
) -> None:
    ns = world["ns_a"]

    with pytest.raises(IntegrityError):
        await _insert(app_db, ns, _job_row(ns, world["job_a"], **{column: None}))


async def test_existing_sources_still_valid(
    app_db: Database, world: dict[str, uuid.UUID], migrated_db: DbUrls
) -> None:
    ns = world["ns_a"]
    await _insert(app_db, ns, _job_row(ns, world["job_a"]))
    await _insert(app_db, ns, _indexing_row(ns))

    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        sources = (
            (await session.execute(text("SELECT source FROM usage_event ORDER BY source")))
            .scalars()
            .all()
        )
    assert sources == ["indexing", "job"]

    query = text(
        "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
        "WHERE conname = 'ck_usage_event_source_valid'"
    )
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        definition = (await conn.execute(query)).scalar_one()
    assert set(re.findall(r"'([a-z_]+)'", definition)) == {s.value for s in UsageSource}


async def test_request_source_requires_request_id_and_no_job_or_document(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]
    req_id = uuid.uuid4()
    await _insert(app_db, ns, _request_row(ns, request_id=req_id))

    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        stored = (
            await session.execute(
                text(
                    "SELECT source, request_id, job_id, job_attempt, "
                    "document_id, document_key, collection_key "
                    "FROM usage_event WHERE request_id = :req_id"
                ),
                {"req_id": req_id},
            )
        ).one()
    assert tuple(stored) == ("request", req_id, None, None, None, None, None)

    invalid_rows: list[dict[str, Any]] = [
        _request_row(ns, request_id=None),
        _request_row(ns, job_id=world["job_a"]),
        _request_row(ns, job_attempt=1),
        _request_row(ns, document_id=uuid.uuid4()),
        _request_row(ns, document_key="doc"),
        _request_row(ns, collection_key="col"),
        _job_row(ns, world["job_a"], request_id=uuid.uuid4()),
        _indexing_row(ns, request_id=uuid.uuid4()),
    ]
    for bad_row in invalid_rows:
        with pytest.raises(IntegrityError, match="ck_usage_event_source_columns_match"):
            await _insert(app_db, ns, bad_row)


async def test_usage_event_request_isolation(app_db: Database, world: dict[str, uuid.UUID]) -> None:
    req_a = uuid.uuid4()
    req_b = uuid.uuid4()
    await _insert(app_db, world["ns_a"], _request_row(world["ns_a"], request_id=req_a))
    await _insert(app_db, world["ns_b"], _request_row(world["ns_b"], request_id=req_b))

    select_ids = text("SELECT request_id FROM usage_event WHERE source = 'request'")
    async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_a"])) as session:
        seen_a = (await session.execute(select_ids)).scalars().all()
    async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_b"])) as session:
        seen_b = (await session.execute(select_ids)).scalars().all()
    async with app_db.engine.connect() as conn:
        seen_unset = (await conn.execute(select_ids)).scalars().all()

    assert seen_a == [req_a]
    assert seen_b == [req_b]
    assert seen_unset == []

    # Namespace A cannot insert a request usage row belonging to namespace B.
    with pytest.raises(DBAPIError):
        await _insert(app_db, world["ns_a"], _request_row(world["ns_b"]))
