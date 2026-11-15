import asyncio
import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, ProgrammingError

from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from tests.integration.conftest import DbUrls, downgrade_base, upgrade_head
from tests.integration.seeding import owner_engine, seed_api_key, seed_client_app, seed_namespace

pytestmark = pytest.mark.integration

LIST_NS = text("SELECT id FROM namespace ORDER BY external_key")
LOCK_NS = text("SELECT status FROM namespace WHERE id = :id FOR SHARE")


@pytest.fixture
async def world(migrated_db: DbUrls) -> dict[str, uuid.UUID]:
    async with owner_engine(migrated_db) as eng:
        app_a = await seed_client_app(eng, "a")
        app_b = await seed_client_app(eng, "b")
        return {
            "app_a": app_a,
            "app_b": app_b,
            "ns_a1": await seed_namespace(eng, app_a, "a1"),
            "ns_a2": await seed_namespace(eng, app_a, "a2"),
            "ns_b1": await seed_namespace(eng, app_b, "b1"),
            "key_a": await seed_api_key(eng, app_a, b"\x01" * 32),
        }


async def test_namespace_rows_invisible_under_other_client_app_context(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    async with app_db.unit_of_work(RlsContext(client_app_id=world["app_b"])) as session:
        visible = (await session.execute(LIST_NS)).scalars().all()

    assert visible == [world["ns_b1"]]


async def test_client_app_context_sees_all_own_namespaces(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    async with app_db.unit_of_work(RlsContext(client_app_id=world["app_a"])) as session:
        visible = (await session.execute(LIST_NS)).scalars().all()

    assert visible == [world["ns_a1"], world["ns_a2"]]


async def test_namespace_visible_with_only_namespace_context(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_a1"])) as session:
        visible = (await session.execute(LIST_NS)).scalars().all()

    assert visible == [world["ns_a1"]]


async def test_namespace_context_does_not_expose_sibling_namespaces(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_a1"])) as session:
        sibling = (
            await session.execute(
                text("SELECT count(*) FROM namespace WHERE id = :id"), {"id": world["ns_a2"]}
            )
        ).scalar_one()

    assert sibling == 0


async def test_empty_context_sees_no_namespaces(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    async with app_db.engine.connect() as conn:
        count = (await conn.execute(text("SELECT count(*) FROM namespace"))).scalar_one()

    assert count == 0


@pytest.mark.parametrize("scope", ["client_app", "namespace"])
async def test_app_role_can_lock_own_namespace_for_share(
    app_db: Database, world: dict[str, uuid.UUID], scope: str
) -> None:
    context = (
        RlsContext(client_app_id=world["app_a"])
        if scope == "client_app"
        else RlsContext(namespace_id=world["ns_a1"])
    )

    async with app_db.unit_of_work(context) as session:
        status = (await session.execute(LOCK_NS, {"id": world["ns_a1"]})).scalar_one()

    assert status == "active"


async def test_lock_for_share_cannot_reach_other_client_apps_namespace(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_a1"])) as session:
        rows = (await session.execute(LOCK_NS, {"id": world["ns_b1"]})).all()

    assert rows == []


async def test_app_role_can_update_status_and_frozen_at(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_a1"])) as session:
        result = await session.execute(
            text("UPDATE namespace SET status = 'frozen', frozen_at = now() WHERE id = :id"),
            {"id": world["ns_a1"]},
        )

    assert result.rowcount == 1  # type: ignore[attr-defined]  # reason: CursorResult


@pytest.mark.parametrize("column", ["client_app_id", "external_key", "id"])
async def test_app_role_cannot_update_namespace_identity_columns(
    app_db: Database, world: dict[str, uuid.UUID], column: str
) -> None:
    value = world["app_b"] if column != "external_key" else "renamed"
    if column == "id":
        value = uuid.uuid4()

    with pytest.raises(ProgrammingError, match="permission denied"):
        async with app_db.unit_of_work(RlsContext(client_app_id=world["app_a"])) as session:
            await session.execute(
                text(f"UPDATE namespace SET {column} = :v WHERE id = :id"),  # noqa: S608
                {"v": value, "id": world["ns_a1"]},
            )


async def test_app_role_cannot_update_namespace_client_app_id(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    with pytest.raises(ProgrammingError, match="permission denied"):
        async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_a1"])) as session:
            await session.execute(
                text("UPDATE namespace SET client_app_id = :c WHERE id = :id"),
                {"c": world["app_b"], "id": world["ns_a1"]},
            )


async def test_app_role_can_insert_namespace_under_own_client_app_context(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    async with app_db.unit_of_work(RlsContext(client_app_id=world["app_a"])) as session:
        new_id = (
            await session.execute(
                text(
                    "INSERT INTO namespace (client_app_id, external_key) "
                    "VALUES (:c, 'new') RETURNING id"
                ),
                {"c": world["app_a"]},
            )
        ).scalar_one()

    assert isinstance(new_id, uuid.UUID)


async def test_app_role_cannot_insert_namespace_for_other_client_app(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    with pytest.raises(DBAPIError, match="row-level security"):
        async with app_db.unit_of_work(RlsContext(client_app_id=world["app_a"])) as session:
            await session.execute(
                text("INSERT INTO namespace (client_app_id, external_key) VALUES (:c, 'x')"),
                {"c": world["app_b"]},
            )


async def test_namespace_only_context_cannot_insert_namespace(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    fixed_id = world["ns_a1"]  # would satisfy the id branch if INSERT used it

    with pytest.raises(DBAPIError, match="row-level security"):
        async with app_db.unit_of_work(RlsContext(namespace_id=fixed_id)) as session:
            await session.execute(
                text(
                    "INSERT INTO namespace (id, client_app_id, external_key) VALUES (:id, :c, 'x')"
                ),
                {"id": uuid.uuid4(), "c": world["app_b"]},
            )


async def test_app_role_cannot_delete_namespace(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    with pytest.raises(ProgrammingError, match="permission denied"):
        async with app_db.unit_of_work(RlsContext(client_app_id=world["app_a"])) as session:
            await session.execute(text("DELETE FROM namespace"))


async def test_app_role_cannot_insert_api_key(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    with pytest.raises(ProgrammingError, match="permission denied"):
        async with app_db.unit_of_work(RlsContext(client_app_id=world["app_a"])) as session:
            await session.execute(
                text(
                    "INSERT INTO api_key (client_app_id, key_hash, key_prefix) "
                    "VALUES (:c, :h, 'qmk_x')"
                ),
                {"c": world["app_a"], "h": b"\x02" * 32},
            )


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE api_key SET revoked_at = now()",
        "DELETE FROM api_key",
        "UPDATE client_app SET name = 'x'",
        "DELETE FROM client_app",
        "INSERT INTO client_app (name) VALUES ('x')",
    ],
)
async def test_app_role_cannot_write_control_plane_tables(
    app_db: Database, world: dict[str, uuid.UUID], statement: str
) -> None:
    with pytest.raises(ProgrammingError, match="permission denied"):
        async with app_db.unit_of_work(RlsContext(client_app_id=world["app_a"])) as session:
            await session.execute(text(statement))


async def test_app_role_can_read_control_plane_tables(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    async with app_db.unit_of_work(RlsContext(client_app_id=world["app_a"])) as session:
        keys = (await session.execute(text("SELECT count(*) FROM api_key"))).scalar_one()
        apps = (await session.execute(text("SELECT count(*) FROM client_app"))).scalar_one()

    assert (keys, apps) == (1, 2)


async def test_api_key_hash_is_unique(migrated_db: DbUrls, world: dict[str, uuid.UUID]) -> None:
    async with owner_engine(migrated_db) as eng:
        with pytest.raises(DBAPIError, match="uq_api_key_key_hash"):
            await seed_api_key(eng, world["app_b"], b"\x01" * 32)


async def test_namespace_external_key_unique_per_client_app(
    migrated_db: DbUrls, world: dict[str, uuid.UUID]
) -> None:
    async with owner_engine(migrated_db) as eng:
        with pytest.raises(DBAPIError, match="uq_namespace_client_app_external"):
            await seed_namespace(eng, world["app_a"], "a1")
        other = await seed_namespace(eng, world["app_b"], "a1")  # same key, other app is fine

    assert isinstance(other, uuid.UUID)


async def test_namespace_status_rejects_unknown_value(
    migrated_db: DbUrls, world: dict[str, uuid.UUID]
) -> None:
    async with owner_engine(migrated_db) as eng:
        with pytest.raises(DBAPIError, match="ck_namespace_status_valid"):  # noqa: PT012
            async with eng.begin() as conn:
                await conn.execute(
                    text("SELECT set_config('app.client_app_id', :c, true)"),
                    {"c": str(world["app_a"])},
                )
                await conn.execute(
                    text("UPDATE namespace SET status = 'bogus' WHERE id = :id"),
                    {"id": world["ns_a1"]},
                )


async def test_downgrade_drops_control_plane_and_upgrade_restores_it(
    migrated_db: DbUrls,
) -> None:
    probe = text(
        "SELECT count(*) FROM pg_tables WHERE schemaname = 'public' "
        "AND tablename IN ('client_app', 'api_key', 'namespace')"
    )
    await asyncio.to_thread(downgrade_base, migrated_db.owner)
    try:
        async with owner_engine(migrated_db) as eng, eng.connect() as conn:
            after_down = (await conn.execute(probe)).scalar_one()
    finally:
        await asyncio.to_thread(upgrade_head, migrated_db.owner)
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        after_up = (await conn.execute(probe)).scalar_one()
        rls = (
            await conn.execute(
                text(
                    "SELECT relrowsecurity, relforcerowsecurity FROM pg_class "
                    "WHERE relname = 'namespace'"
                )
            )
        ).one()

    assert (after_down, after_up) == (0, 3)
    assert tuple(rls) == (True, True)
