import uuid

import pytest
from sqlalchemy import text

from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database

pytestmark = pytest.mark.integration

APP = uuid.uuid4()
NS = uuid.uuid4()
SHOW = text(
    "SELECT current_setting('app.client_app_id', true), current_setting('app.namespace_id', true)"
)


async def test_unit_of_work_sets_namespace_id_transaction_local(app_db: Database) -> None:
    async with app_db.unit_of_work(RlsContext(client_app_id=APP, namespace_id=NS)) as session:
        client_app_id, namespace_id = (await session.execute(SHOW)).one()
        role = (await session.execute(text("SELECT current_user"))).scalar_one()

    assert (client_app_id, namespace_id) == (str(APP), str(NS))
    assert role == "qumind_app"


async def test_client_app_only_context_leaves_namespace_unset(app_db: Database) -> None:
    async with app_db.unit_of_work(RlsContext(client_app_id=APP)) as session:
        client_app_id, namespace_id = (await session.execute(SHOW)).one()

    assert client_app_id == str(APP)
    assert namespace_id == ""


async def test_context_cleared_after_commit(app_db: Database) -> None:
    async with app_db.unit_of_work(RlsContext(client_app_id=APP, namespace_id=NS)):
        pass

    # Same pool, likely the same physical connection: nothing may leak.
    async with app_db.engine.connect() as conn:
        values = (await conn.execute(SHOW)).one()
    assert values[0] in (None, "")
    assert values[1] in (None, "")


async def test_context_cleared_after_rollback(app_db: Database) -> None:
    with pytest.raises(RuntimeError):
        async with app_db.unit_of_work(RlsContext(namespace_id=NS)):
            raise RuntimeError("boom")

    async with app_db.engine.connect() as conn:
        values = (await conn.execute(SHOW)).one()
    assert values[1] in (None, "")


async def test_app_role_cannot_bypass_rls(app_db: Database) -> None:
    async with app_db.unit_of_work(RlsContext(namespace_id=NS)) as session:
        row = (
            await session.execute(
                text("SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user")
            )
        ).one()

    assert tuple(row) == (False, False)
