import asyncio
import uuid

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from pydantic import SecretStr
from sqlalchemy import text
from sqlalchemy.engine import Connection

from qumind.core.db.base import Base
from qumind.core.db.engine import create_engine
from qumind.core.db.models_registry import import_all_models
from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from tests.integration.conftest import DbUrls, downgrade_base, upgrade_head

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
