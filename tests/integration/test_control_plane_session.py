import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from qumind.core.db.session import Database
from tests.integration.conftest import DbUrls
from tests.integration.seeding import (
    owner_engine,
    seed_api_key,
    seed_client_app,
    seed_namespace,
)

pytestmark = pytest.mark.integration

SHOW = text(
    "SELECT current_setting('app.client_app_id', true), current_setting('app.namespace_id', true)"
)


async def test_control_plane_session_sets_no_rls_context(app_db: Database) -> None:
    async with app_db.control_plane_session() as session:
        values = (await session.execute(SHOW)).one()

    assert values in {(None, None), ("", "")}


async def test_control_plane_session_fails_closed_on_namespaced_tables(
    app_db: Database, migrated_db: DbUrls
) -> None:
    async with owner_engine(migrated_db) as engine:
        app_id = await seed_client_app(engine)
        await seed_api_key(engine, app_id, b"h" * 32)
        await seed_namespace(engine, app_id)

    async with app_db.control_plane_session() as session:
        namespaces = (await session.execute(text("SELECT count(*) FROM namespace"))).scalar_one()
        apps = (await session.execute(text("SELECT count(*) FROM client_app"))).scalar_one()
        keys = (await session.execute(text("SELECT count(*) FROM api_key"))).scalar_one()

    assert (namespaces, apps, keys) == (0, 1, 1)


async def test_control_plane_session_is_read_only_for_app_role(app_db: Database) -> None:
    with pytest.raises(DBAPIError):
        async with app_db.control_plane_session() as session:
            await session.execute(text("INSERT INTO client_app (name) VALUES ('x')"))

    async with app_db.control_plane_session() as session:
        assert (await session.execute(text("SELECT count(*) FROM client_app"))).scalar_one() == 0
