import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, ProgrammingError

from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.tenancy.errors import NamespaceFrozen, NamespaceNotFound, NamespacePurging
from qumind.core.tenancy.models import NamespaceStatus
from qumind.core.tenancy.repo import NamespaceRepo
from qumind.core.tenancy.service import NamespaceService, acquire_write_fence, require_active
from tests.integration.conftest import DbUrls
from tests.integration.seeding import (
    owner_engine,
    seed_client_app,
    seed_namespace,
    set_namespace_status,
)

pytestmark = pytest.mark.integration

SVC = NamespaceService()


@pytest.fixture
async def apps(migrated_db: DbUrls) -> tuple[uuid.UUID, uuid.UUID]:
    async with owner_engine(migrated_db) as eng:
        return await seed_client_app(eng, "a"), await seed_client_app(eng, "b")


async def test_ensure_namespace_is_idempotent(
    app_db: Database, apps: tuple[uuid.UUID, uuid.UUID]
) -> None:
    app_a, _ = apps
    async with app_db.unit_of_work(RlsContext(client_app_id=app_a)) as s:
        first = await SVC.ensure_namespace(s, app_a, "ns")
    async with app_db.unit_of_work(RlsContext(client_app_id=app_a)) as s:
        second = await SVC.ensure_namespace(s, app_a, "ns")
        count = (await s.execute(text("SELECT count(*) FROM namespace"))).scalar_one()

    assert first == second
    assert count == 1
    assert first.status is NamespaceStatus.ACTIVE


async def test_ensure_namespace_does_not_unfreeze_or_revive_purging(
    app_db: Database, apps: tuple[uuid.UUID, uuid.UUID], migrated_db: DbUrls
) -> None:
    app_a, _ = apps
    async with app_db.unit_of_work(RlsContext(client_app_id=app_a)) as s:
        await SVC.ensure_namespace(s, app_a, "frozen")
        frozen = await SVC.freeze(s, app_a, "frozen")
        purging = await SVC.ensure_namespace(s, app_a, "purging")
    async with owner_engine(migrated_db) as eng:
        await set_namespace_status(eng, app_a, purging.id, "purging")

    async with app_db.unit_of_work(RlsContext(client_app_id=app_a)) as s:
        again = await SVC.ensure_namespace(s, app_a, "frozen")
        with pytest.raises(NamespaceNotFound):
            await SVC.ensure_namespace(s, app_a, "purging")

    assert again.status is NamespaceStatus.FROZEN
    assert again.frozen_at == frozen.frozen_at
    async with app_db.unit_of_work(RlsContext(namespace_id=purging.id)) as s:
        status = (await s.execute(text("SELECT status FROM namespace"))).scalar_one()
    assert status == "purging"


async def test_namespace_of_other_client_app_is_not_found(
    app_db: Database, apps: tuple[uuid.UUID, uuid.UUID], migrated_db: DbUrls
) -> None:
    app_a, app_b = apps
    async with owner_engine(migrated_db) as eng:
        await seed_namespace(eng, app_b, "theirs")

    async with app_db.unit_of_work(RlsContext(client_app_id=app_a)) as s:
        with pytest.raises(NamespaceNotFound):
            await SVC.get_by_external_key(s, app_a, "theirs")
        with pytest.raises(NamespaceNotFound):
            await SVC.freeze(s, app_a, "theirs")


async def test_frozen_namespace_require_active_raises_namespace_frozen(
    app_db: Database, apps: tuple[uuid.UUID, uuid.UUID]
) -> None:
    app_a, _ = apps
    async with app_db.unit_of_work(RlsContext(client_app_id=app_a)) as s:
        await SVC.ensure_namespace(s, app_a, "ns")
        frozen = await SVC.freeze(s, app_a, "ns")

    with pytest.raises(NamespaceFrozen) as exc:
        require_active(frozen)
    assert exc.value.code == "namespace_frozen"


async def test_freeze_preserves_data(app_db: Database, apps: tuple[uuid.UUID, uuid.UUID]) -> None:
    app_a, _ = apps
    async with app_db.unit_of_work(RlsContext(client_app_id=app_a)) as s:
        created = await SVC.ensure_namespace(s, app_a, "ns")
        frozen = await SVC.freeze(s, app_a, "ns")
        refrozen = await SVC.freeze(s, app_a, "ns")
        thawed = await SVC.unfreeze(s, app_a, "ns")

    assert frozen.status is NamespaceStatus.FROZEN
    assert frozen.frozen_at is not None
    assert refrozen.frozen_at == frozen.frozen_at
    assert thawed.status is NamespaceStatus.ACTIVE
    assert thawed.frozen_at is None
    assert (thawed.id, thawed.external_key, thawed.created_at) == (
        created.id,
        created.external_key,
        created.created_at,
    )


async def test_write_fence_rejects_purging_namespace(
    app_db: Database, apps: tuple[uuid.UUID, uuid.UUID], migrated_db: DbUrls
) -> None:
    app_a, _ = apps
    async with owner_engine(migrated_db) as eng:
        ns = await seed_namespace(eng, app_a)
        await set_namespace_status(eng, app_a, ns, "purging")

    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as s:
        with pytest.raises(NamespacePurging):
            await acquire_write_fence(s, ns)


async def test_write_fence_rejects_missing_namespace(app_db: Database) -> None:
    missing = uuid.uuid4()
    async with app_db.unit_of_work(RlsContext(namespace_id=missing)) as s:
        with pytest.raises(NamespacePurging):
            await acquire_write_fence(s, missing)


async def test_write_fence_allows_frozen_namespace(
    app_db: Database, apps: tuple[uuid.UUID, uuid.UUID], migrated_db: DbUrls
) -> None:
    app_a, _ = apps
    async with owner_engine(migrated_db) as eng:
        ns = await seed_namespace(eng, app_a)
        await set_namespace_status(eng, app_a, ns, "frozen")

    async with app_db.unit_of_work(RlsContext(client_app_id=app_a, namespace_id=ns)) as s:
        await acquire_write_fence(s, ns)


async def test_write_fence_works_with_only_namespace_context(
    app_db: Database, apps: tuple[uuid.UUID, uuid.UUID], migrated_db: DbUrls
) -> None:
    app_a, _ = apps
    async with owner_engine(migrated_db) as eng:
        ns = await seed_namespace(eng, app_a)

    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as s:
        await acquire_write_fence(s, ns)


async def test_write_fence_for_other_namespace_is_rejected(
    app_db: Database, apps: tuple[uuid.UUID, uuid.UUID], migrated_db: DbUrls
) -> None:
    app_a, app_b = apps
    async with owner_engine(migrated_db) as eng:
        mine = await seed_namespace(eng, app_a, "mine")
        theirs = await seed_namespace(eng, app_b, "theirs")

    async with app_db.unit_of_work(RlsContext(namespace_id=mine)) as s:
        with pytest.raises(NamespacePurging):
            await acquire_write_fence(s, theirs)


async def test_repo_cross_client_read_update_delete_isolation(
    app_db: Database, apps: tuple[uuid.UUID, uuid.UUID], migrated_db: DbUrls
) -> None:
    app_a, app_b = apps
    repo = NamespaceRepo()
    async with owner_engine(migrated_db) as eng:
        theirs = await seed_namespace(eng, app_b, "theirs")

    async with app_db.unit_of_work(RlsContext(client_app_id=app_a)) as s:
        read = await repo.get_by_id(s, app_a, theirs)
        read_by_key = await repo.get_by_external_key(s, app_a, "theirs")
        updated = await repo.set_status(
            s, app_a, theirs, status=NamespaceStatus.FROZEN, frozen_at=None
        )
        raw_update = await s.execute(
            text("UPDATE namespace SET status = 'frozen' WHERE id = :i"), {"i": theirs}
        )
    assert (read, read_by_key, updated) == (None, None, None)
    assert raw_update.rowcount == 0  # type: ignore[attr-defined]  # CursorResult at runtime

    async with app_db.unit_of_work(RlsContext(client_app_id=app_b)) as s:
        row = await repo.get_by_id(s, app_b, theirs)
    assert row is not None
    assert row.status is NamespaceStatus.ACTIVE


async def test_app_role_cannot_delete_namespaces(
    app_db: Database, apps: tuple[uuid.UUID, uuid.UUID], migrated_db: DbUrls
) -> None:
    app_a, _ = apps
    async with owner_engine(migrated_db) as eng:
        ns = await seed_namespace(eng, app_a)

    with pytest.raises((ProgrammingError, DBAPIError)):
        async with app_db.unit_of_work(RlsContext(client_app_id=app_a)) as s:
            await s.execute(text("DELETE FROM namespace WHERE id = :i"), {"i": ns})


async def _flip_to_purging_with_lock_timeout(
    urls: DbUrls, client_app_id: uuid.UUID, namespace_id: uuid.UUID
) -> None:
    async with owner_engine(urls) as eng, eng.begin() as conn:
        await conn.execute(
            text("SELECT set_config('app.client_app_id', :c, true)"), {"c": str(client_app_id)}
        )
        await conn.execute(text("SET LOCAL lock_timeout = '300ms'"))
        await conn.execute(
            text("UPDATE namespace SET status = 'purging' WHERE id = :i"), {"i": namespace_id}
        )


async def test_write_fence_blocks_concurrent_purge_flip_until_writer_ends(
    app_db: Database, apps: tuple[uuid.UUID, uuid.UUID], migrated_db: DbUrls
) -> None:
    app_a, _ = apps
    async with owner_engine(migrated_db) as eng:
        ns = await seed_namespace(eng, app_a)

    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as writer:
        await acquire_write_fence(writer, ns)

        # Purger (owner role) tries to flip to purging while the writer holds the fence.
        with pytest.raises(DBAPIError, match=r"lock timeout"):
            await _flip_to_purging_with_lock_timeout(migrated_db, app_a, ns)

    # Writer's transaction has ended: the flip now goes through, and the fence rejects.
    async with owner_engine(migrated_db) as eng:
        await set_namespace_status(eng, app_a, ns, "purging")
    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as late_writer:
        with pytest.raises(NamespacePurging):
            await acquire_write_fence(late_writer, ns)


async def test_put_namespace_on_purging_key_raises_purging_not_not_found(
    app_db: Database, apps: tuple[uuid.UUID, uuid.UUID], migrated_db: DbUrls
) -> None:
    app_a, _ = apps
    async with owner_engine(migrated_db) as eng:
        ns = await seed_namespace(eng, app_a, "going")
        await set_namespace_status(eng, app_a, ns, "purging")

    async with app_db.unit_of_work(RlsContext(client_app_id=app_a)) as s:
        with pytest.raises(NamespacePurging):
            await SVC.put_namespace(s, app_a, "going")


async def test_namespace_repo_filters_by_client_app_even_when_rls_shows_other_rows(
    app_db: Database, apps: tuple[uuid.UUID, uuid.UUID], migrated_db: DbUrls
) -> None:
    """RLS context shows B's row to A's lookup; only the explicit client_app filter hides it."""
    app_a, app_b = apps
    async with owner_engine(migrated_db) as eng:
        ns_a = await seed_namespace(eng, app_a, "ns")
        ns_b = await seed_namespace(eng, app_b, "ns")
    repo = NamespaceRepo()

    async with app_db.unit_of_work(RlsContext(namespace_id=ns_b)) as s:
        # A's client app id with B's namespace visible to RLS: only the explicit filter hides it
        assert await repo.get_by_external_key(s, app_a, "ns") is None
        assert await repo.get_by_id(s, app_a, ns_b) is None
        assert (
            await repo.set_status(s, app_a, ns_b, status=NamespaceStatus.FROZEN, frozen_at=None)
            is None
        )
        # sanity: the same row resolves for its own client app
        mine = await repo.get_by_external_key(s, app_b, "ns")
        assert mine is not None
        assert mine.id == ns_b
        assert mine.status is NamespaceStatus.ACTIVE
    assert ns_a != ns_b
