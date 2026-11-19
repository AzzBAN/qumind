"""Collection key resolution as the non-owner app role (plan B28)."""

import uuid
from dataclasses import dataclass

import pytest

from qumind.core.db.session import Database
from qumind.core.documents.repo import CollectionRepo
from qumind.core.jobs.context import DbCollections
from qumind.core.jobs.errors import CollectionKeysNotFound
from tests.integration.retrieval.rig import ctx, make_collection
from tests.integration.seeding import owner_engine, seed_client_app, seed_namespace
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration


@dataclass(frozen=True, slots=True)
class World:
    ns_a: uuid.UUID
    ns_b: uuid.UUID


@pytest.fixture
async def world(migrated_db: DbUrls) -> World:
    async with owner_engine(migrated_db) as eng:
        app = await seed_client_app(eng, "a")
        return World(
            ns_a=await seed_namespace(eng, app, "a"), ns_b=await seed_namespace(eng, app, "b")
        )


async def test_ids_for_keys_returns_only_known_keys_of_the_namespace(
    app_db: Database, world: World
) -> None:
    one = await make_collection(app_db, world.ns_a, "one")
    two = await make_collection(app_db, world.ns_a, "two")

    async with app_db.unit_of_work(ctx(world.ns_a)) as session:
        found = await CollectionRepo().ids_for_keys(session, world.ns_a, ["two", "one", "x"])

    assert found == {"one": one, "two": two}


async def test_ids_for_keys_cross_namespace_isolation(app_db: Database, world: World) -> None:
    mine = await make_collection(app_db, world.ns_a, "shared-key")
    theirs = await make_collection(app_db, world.ns_b, "shared-key")
    only_b = await make_collection(app_db, world.ns_b, "only-b")

    async with app_db.unit_of_work(ctx(world.ns_a)) as session:
        own = await CollectionRepo().ids_for_keys(session, world.ns_a, ["shared-key", "only-b"])
        # Named namespace B while the RLS context is A: filtered by both layers.
        foreign = await CollectionRepo().ids_for_keys(session, world.ns_b, ["shared-key"])
    async with app_db.unit_of_work(ctx(world.ns_b)) as session:
        reverse = await CollectionRepo().ids_for_keys(session, world.ns_a, ["shared-key"])

    assert own == {"shared-key": mine}
    assert theirs != mine
    assert only_b not in own.values()
    assert foreign == {}
    assert reverse == {}


async def test_collection_port_never_resolves_other_namespace_collection(
    app_db: Database, world: World
) -> None:
    await make_collection(app_db, world.ns_b, "secret")
    port = DbCollections(app_db, world.ns_a)

    with pytest.raises(CollectionKeysNotFound) as caught:
        await port.ids_for_keys(["secret"])

    assert caught.value.data == {
        "reason": "collection_keys_not_found",
        "collection_keys": ["secret"],
    }


async def test_collection_port_resolves_own_keys_in_input_order(
    app_db: Database, world: World
) -> None:
    one = await make_collection(app_db, world.ns_a, "one")
    two = await make_collection(app_db, world.ns_a, "two")

    ids = await DbCollections(app_db, world.ns_a).ids_for_keys(["two", "one", "two"])

    assert ids == (two, one)
