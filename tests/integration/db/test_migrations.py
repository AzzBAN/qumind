import pytest
from pydantic import SecretStr
from sqlalchemy import text

from qumind.core.db.engine import create_engine
from tests.integration.conftest import DbUrls, downgrade_base, upgrade_head

pytestmark = pytest.mark.integration


async def test_upgrade_downgrade_upgrade_cycle_succeeds_as_owner(migrated_db: DbUrls) -> None:
    # alembic runs its own event loop, so run it off this test's loop.
    import asyncio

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
