import uuid

import pytest
from pydantic import SecretStr
from sqlalchemy import text

from qumind.core.db.engine import create_engine
from tests.integration.conftest import DbUrls
from tests.integration.seeding import owner_engine, seed_client_app, seed_namespace

pytestmark = pytest.mark.integration

GUC = text("SELECT current_setting('app.client_app_id', true)")
PID = text("SELECT pg_backend_pid()")
COUNT_NS = text("SELECT count(*) FROM namespace")


async def test_session_level_guc_does_not_leak_to_next_pool_checkout(
    migrated_db: DbUrls,
) -> None:
    async with owner_engine(migrated_db) as owner:
        app_id = await seed_client_app(owner, "leak")
        await seed_namespace(owner, app_id, "leak-ns")
    engine = create_engine(SecretStr(migrated_db.app), pool_size=1)
    try:
        async with engine.connect() as conn:
            first_pid = (await conn.execute(PID)).scalar_one()
            # Non-local SET: session-level; once committed it survives the pool's rollback.
            await conn.execute(text(f"SET app.client_app_id = '{uuid.UUID(str(app_id))}'"))
            assert (await conn.execute(COUNT_NS)).scalar_one() == 1
            await conn.commit()

        async with engine.connect() as conn:
            second_pid = (await conn.execute(PID)).scalar_one()
            leaked = (await conn.execute(GUC)).scalar_one()
            visible = (await conn.execute(COUNT_NS)).scalar_one()
    finally:
        await engine.dispose()

    assert second_pid == first_pid, "test must reuse the same physical connection"
    assert leaked in (None, "")
    assert visible == 0
