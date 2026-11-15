import base64
import os
import uuid

import pytest
from pydantic import SecretStr
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.auth.admin_repo import AdminAuthRepo
from qumind.core.auth.errors import InvalidApiKey
from qumind.core.auth.keys import generate_key, hash_key
from qumind.core.auth.repo import AuthRepo
from qumind.core.auth.secrets import decrypt_secret, encrypt_secret
from qumind.core.auth.service import AuthService
from qumind.core.db.session import Database
from tests.integration.conftest import DbUrls
from tests.integration.seeding import owner_engine

pytestmark = pytest.mark.integration

PEPPER = SecretStr("integration-pepper")


def _service(app_db: Database) -> AuthService:
    return AuthService(app_db.control_plane_session, PEPPER)


async def _admin_create(
    urls: DbUrls, name: str, keys: int = 1
) -> tuple[uuid.UUID, list[tuple[uuid.UUID, str]]]:
    async with owner_engine(urls) as engine, AsyncSession(engine) as session, session.begin():
        repo = AdminAuthRepo(session)
        app = await repo.create_client_app(name)
        created: list[tuple[uuid.UUID, str]] = []
        for i in range(keys):
            key = generate_key(PEPPER)
            rec = await repo.create_api_key(app.id, key.key_hash, key.key_prefix, f"k{i}")
            created.append((rec.id, key.raw))
        return app.id, created


async def test_resolve_key_returns_owning_client_app(app_db: Database, migrated_db: DbUrls) -> None:
    app_id, [(_, raw)] = await _admin_create(migrated_db, "a")

    app = await _service(app_db).resolve_api_key(raw)

    assert app.id == app_id
    assert app.name == "a"


async def test_revoked_key_is_rejected(app_db: Database, migrated_db: DbUrls) -> None:
    app_id, [(key_id, raw)] = await _admin_create(migrated_db, "a")
    async with (
        owner_engine(migrated_db) as engine,
        AsyncSession(engine) as session,
        session.begin(),
    ):
        assert await AdminAuthRepo(session).revoke_api_key(app_id, key_id)

    with pytest.raises(InvalidApiKey):
        await _service(app_db).resolve_api_key(raw)


async def test_multiple_active_keys_per_client_app(app_db: Database, migrated_db: DbUrls) -> None:
    app_id, keys = await _admin_create(migrated_db, "a", keys=2)
    service = _service(app_db)

    resolved = [(await service.resolve_api_key(raw)).id for _, raw in keys]

    assert resolved == [app_id, app_id]


async def test_key_of_app_a_never_resolves_to_app_b(app_db: Database, migrated_db: DbUrls) -> None:
    app_a, [(_, raw_a)] = await _admin_create(migrated_db, "a")
    app_b, [(_, raw_b)] = await _admin_create(migrated_db, "b")
    service = _service(app_db)

    assert (await service.resolve_api_key(raw_a)).id == app_a
    assert (await service.resolve_api_key(raw_b)).id == app_b


@pytest.mark.parametrize("raw", ["", "qmk_" + "a" * 43, "garbage"])
async def test_unknown_or_malformed_key_is_rejected(app_db: Database, raw: str) -> None:
    with pytest.raises(InvalidApiKey):
        await _service(app_db).resolve_api_key(raw)


async def test_revoke_is_scoped_to_owning_client_app(migrated_db: DbUrls) -> None:
    _, [(key_a, _)] = await _admin_create(migrated_db, "a")
    app_b, _ = await _admin_create(migrated_db, "b")
    async with (
        owner_engine(migrated_db) as engine,
        AsyncSession(engine) as session,
        session.begin(),
    ):
        assert not await AdminAuthRepo(session).revoke_api_key(app_b, key_a)


async def test_app_session_cannot_write_control_plane(app_db: Database) -> None:
    async with app_db.control_plane_session() as session:
        with pytest.raises(DBAPIError):
            await AdminAuthRepo(session).create_client_app("x")


async def test_list_api_keys_returns_only_that_apps_keys_in_order(migrated_db: DbUrls) -> None:
    app_a, keys_a = await _admin_create(migrated_db, "a", keys=2)
    await _admin_create(migrated_db, "b")

    async with (
        owner_engine(migrated_db) as engine,
        AsyncSession(engine) as session,
        session.begin(),
    ):
        listed = await AdminAuthRepo(session).list_api_keys(app_a)

    assert [k.id for k in listed] == [k_id for k_id, _ in keys_a]
    assert {k.client_app_id for k in listed} == {app_a}


async def test_webhook_secret_round_trips_through_owner_write_and_app_read(
    app_db: Database, migrated_db: DbUrls
) -> None:
    enc_key = SecretStr(base64.urlsafe_b64encode(os.urandom(32)).decode())
    app_id, _ = await _admin_create(migrated_db, "a")
    envelope = encrypt_secret("whsec-1", enc_key, app_id.bytes)
    async with (
        owner_engine(migrated_db) as engine,
        AsyncSession(engine) as session,
        session.begin(),
    ):
        assert await AdminAuthRepo(session).set_webhook(app_id, "https://x.test/h", envelope)

    async with app_db.control_plane_session() as session:
        repo = AuthRepo(session)
        stored = await repo.get_webhook_secret_envelope(app_id)
        app = await repo.get_client_app(app_id)

    assert stored is not None
    assert decrypt_secret(stored, enc_key, app_id.bytes) == "whsec-1"
    assert app is not None
    assert app.webhook_url == "https://x.test/h"
    assert app.has_webhook_secret


async def test_set_webhook_for_unknown_app_returns_false(migrated_db: DbUrls) -> None:
    async with (
        owner_engine(migrated_db) as engine,
        AsyncSession(engine) as session,
        session.begin(),
    ):
        assert not await AdminAuthRepo(session).set_webhook(uuid.uuid4(), "https://x.test", b"e")


async def test_unknown_client_app_and_envelope_are_none(app_db: Database) -> None:
    async with app_db.control_plane_session() as session:
        repo = AuthRepo(session)
        assert await repo.get_client_app(uuid.uuid4()) is None
        assert await repo.get_webhook_secret_envelope(uuid.uuid4()) is None


async def test_duplicate_key_hash_is_rejected(migrated_db: DbUrls) -> None:
    app_id, _ = await _admin_create(migrated_db, "a")
    key_hash = hash_key("qmk_dup", PEPPER)

    async with owner_engine(migrated_db) as engine, AsyncSession(engine) as session:
        repo = AdminAuthRepo(session)
        await repo.create_api_key(app_id, key_hash, "qmk_dupl", None)
        with pytest.raises(IntegrityError):
            await repo.create_api_key(app_id, key_hash, "qmk_dupl", None)
        await session.rollback()


async def test_key_prefix_collision_does_not_break_resolution(
    app_db: Database, migrated_db: DbUrls
) -> None:
    app_id, _ = await _admin_create(migrated_db, "a", keys=0)
    k1, k2 = generate_key(PEPPER), generate_key(PEPPER)
    async with (
        owner_engine(migrated_db) as engine,
        AsyncSession(engine) as session,
        session.begin(),
    ):
        repo = AdminAuthRepo(session)
        await repo.create_api_key(app_id, k1.key_hash, "qmk_same", "one")
        await repo.create_api_key(app_id, k2.key_hash, "qmk_same", "two")
    service = _service(app_db)

    assert (await service.resolve_api_key(k1.raw)).id == app_id
    assert (await service.resolve_api_key(k2.raw)).id == app_id
