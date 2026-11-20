import asyncio
import uuid

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from pydantic import SecretStr
from sqlalchemy import text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import DBAPIError

from qumind.core.db.base import Base
from qumind.core.db.engine import create_engine
from qumind.core.db.models_registry import import_all_models
from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from tests.integration.seeding import owner_engine, seed_client_app, seed_job, seed_namespace
from tests.support.postgres import DbUrls, alembic_head, downgrade_base, upgrade_head

pytestmark = pytest.mark.integration

NS_A = uuid.uuid4()
NS_B = uuid.uuid4()


async def test_migrations_upgrade_downgrade_upgrade_on_empty_db(migrated_db: DbUrls) -> None:
    # alembic runs its own event loop, so run it off this test's loop.
    await asyncio.to_thread(upgrade_head, migrated_db.owner)
    await asyncio.to_thread(downgrade_base, migrated_db.owner)
    await asyncio.to_thread(upgrade_head, migrated_db.owner)

    engine = create_engine(SecretStr(migrated_db.owner), pool_size=1)
    try:
        async with engine.connect() as conn:
            found = (
                await conn.execute(text("SELECT 1 FROM pg_extension WHERE extname = 'vector'"))
            ).scalar_one_or_none()
    finally:
        await engine.dispose()
    assert found == 1


def _diff(connection: Connection) -> list[object]:
    return list(compare_metadata(MigrationContext.configure(connection), Base.metadata))


async def test_orm_metadata_matches_database(migrated_db: DbUrls) -> None:
    import_all_models()
    engine = create_engine(SecretStr(migrated_db.owner), pool_size=1)
    try:
        async with engine.connect() as conn:
            drift = await conn.run_sync(_diff)
    finally:
        await engine.dispose()
    assert drift == []


async def test_app_role_cannot_bypass_rls(migrated_db: DbUrls, app_db: Database) -> None:
    owner = create_engine(SecretStr(migrated_db.owner), pool_size=1)
    try:
        async with owner.begin() as conn:
            await conn.execute(text("DROP TABLE IF EXISTS rls_probe"))
            await conn.execute(
                text("CREATE TABLE rls_probe (id serial PRIMARY KEY, namespace_id uuid NOT NULL)")
            )
            # Seed before FORCE RLS, which also binds the owner.
            await conn.execute(
                text("INSERT INTO rls_probe (namespace_id) VALUES (:a), (:a), (:b)"),
                {"a": NS_A, "b": NS_B},
            )
            await conn.execute(text("ALTER TABLE rls_probe ENABLE ROW LEVEL SECURITY"))
            await conn.execute(text("ALTER TABLE rls_probe FORCE ROW LEVEL SECURITY"))
            await conn.execute(
                text(
                    "CREATE POLICY ns_isolation ON rls_probe USING ("
                    "namespace_id = NULLIF(current_setting('app.namespace_id', true), '')::uuid)"
                )
            )
            await conn.execute(text("GRANT SELECT, INSERT ON rls_probe TO qumind_app"))

        count = text("SELECT count(*) FROM rls_probe")
        namespaces = text("SELECT DISTINCT namespace_id FROM rls_probe")
        # No namespace set: fails closed.
        async with app_db.engine.connect() as conn:
            assert (await conn.execute(count)).scalar_one() == 0
        async with app_db.unit_of_work(RlsContext(namespace_id=NS_A)) as session:
            assert (await session.execute(count)).scalar_one() == 2
            assert (await session.execute(namespaces)).scalars().all() == [NS_A]
        # Context set but for another client app only: still no namespace rows.
        async with app_db.unit_of_work(RlsContext(client_app_id=uuid.uuid4())) as session:
            assert (await session.execute(count)).scalar_one() == 0
    finally:
        try:
            async with owner.begin() as conn:
                await conn.execute(text("DROP TABLE IF EXISTS rls_probe"))
        finally:
            await owner.dispose()


async def test_migration_up_down_up(migrated_db: DbUrls, app_db: Database) -> None:
    """0010 <-> 0009 round-trip: existing job/indexing rows survive and schema reverts cleanly."""
    await asyncio.to_thread(downgrade_base, migrated_db.owner, "0009")
    try:
        async with owner_engine(migrated_db) as eng:
            async with eng.connect() as conn:
                col_at_0009 = (
                    await conn.execute(
                        text(
                            "SELECT column_name FROM information_schema.columns "
                            "WHERE table_name = 'usage_event' AND column_name = 'request_id'"
                        )
                    )
                ).scalar_one_or_none()
                idx_at_0009 = (
                    await conn.execute(
                        text("SELECT to_regclass('public.ix_usage_event_namespace_id_request_id')")
                    )
                ).scalar_one()
            assert col_at_0009 is None
            assert idx_at_0009 is None

            app = await seed_client_app(eng, "mig0010")
            ns = await seed_namespace(eng, app, "a")
            job_id = await seed_job(eng, app, ns)

        async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
            await session.execute(
                text(
                    "INSERT INTO usage_event (namespace_id, source, job_id, job_attempt, role, "
                    "model, input_tokens, output_tokens, duration_ms, cost_micros, currency, "
                    "outcome, has_server_usage) "
                    "VALUES (:ns, 'job', :job_id, 1, 'generator', 'm', 1, 2, 3, 4, 'USD', "
                    "'succeeded', true)"
                ),
                {"ns": ns, "job_id": job_id},
            )
            await session.execute(
                text(
                    "INSERT INTO usage_event (namespace_id, source, document_id, document_key, "
                    "collection_key, role, model, input_tokens, output_tokens, duration_ms, "
                    "cost_micros, currency, outcome, has_server_usage) "
                    "VALUES (:ns, 'indexing', :doc_id, 'd', 'c', 'embedder', 'm', 1, 0, 3, 4, "
                    "'USD', 'succeeded', true)"
                ),
                {"ns": ns, "doc_id": uuid.uuid4()},
            )

        await asyncio.to_thread(upgrade_head, migrated_db.owner)

        async with owner_engine(migrated_db) as eng, eng.connect() as conn:
            col_at_0010 = (
                await conn.execute(
                    text(
                        "SELECT data_type, is_nullable FROM information_schema.columns "
                        "WHERE table_name = 'usage_event' AND column_name = 'request_id'"
                    )
                )
            ).one()
            idx_at_0010 = (
                await conn.execute(
                    text("SELECT to_regclass('public.ix_usage_event_namespace_id_request_id')")
                )
            ).scalar_one()
        assert tuple(col_at_0010) == ("uuid", "YES")
        assert idx_at_0010 == "ix_usage_event_namespace_id_request_id"

        async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
            survived = (
                await session.execute(
                    text("SELECT source, request_id FROM usage_event ORDER BY source")
                )
            ).all()
        assert [(r.source, r.request_id) for r in survived] == [
            ("indexing", None),
            ("job", None),
        ]

        # Downgrade succeeds while only job/indexing rows exist.
        await asyncio.to_thread(downgrade_base, migrated_db.owner, "0009")
    finally:
        await asyncio.to_thread(upgrade_head, migrated_db.owner)

    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        version = (await conn.execute(text("SELECT version_num FROM alembic_version"))).scalar_one()
    assert version == alembic_head()


async def test_downgrade_0010_aborts_when_request_rows_exist_and_keeps_force_rls(
    migrated_db: DbUrls, app_db: Database
) -> None:
    async with owner_engine(migrated_db) as eng:
        app = await seed_client_app(eng, "mig0010_guard")
        ns = await seed_namespace(eng, app, "a")

    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        await session.execute(
            text(
                "INSERT INTO usage_event (namespace_id, source, request_id, role, model, "
                "input_tokens, output_tokens, duration_ms, cost_micros, currency, outcome, "
                "has_server_usage) "
                "VALUES (:ns, 'request', :req_id, 'embedder', 'm', 1, 0, 3, 4, 'USD', "
                "'succeeded', true)"
            ),
            {"ns": ns, "req_id": uuid.uuid4()},
        )

    with pytest.raises(
        DBAPIError,
        match=r"cannot downgrade 0010: usage_event still has request rows \(delete them first\)",
    ):
        await asyncio.to_thread(downgrade_base, migrated_db.owner, "0009")

    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        version = (await conn.execute(text("SELECT version_num FROM alembic_version"))).scalar_one()
        forced = (
            await conn.execute(
                text("SELECT relforcerowsecurity FROM pg_class WHERE relname = 'usage_event'")
            )
        ).scalar_one()
    assert version == alembic_head()
    assert forced is True
