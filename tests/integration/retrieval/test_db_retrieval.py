"""``DbRetrieval`` readiness (R3): ``content_not_ready`` only when nothing is indexed at all."""

import uuid
from dataclasses import dataclass

import pytest

from qumind.core.config import TopicSettings
from qumind.core.db.session import Database
from qumind.core.jobs.context import DbRetrieval
from qumind.core.jobs.errors import ContentNotReady
from qumind.core.retrieval.budget import TokenBudget
from qumind.core.retrieval.repo import RetrievalRepo
from qumind.core.retrieval.targeted import TargetedRetriever
from qumind.core.topics.service import TopicService
from tests.integration.retrieval.rig import (
    ctx,
    make_collection,
    make_document,
    scope_of,
    segment,
)
from tests.integration.retrieval.test_targeted import DIGESTION, PHOTO, make_topic
from tests.integration.seeding import owner_engine, seed_client_app, seed_namespace
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration

BUDGET = TokenBudget(max_tokens=10_000)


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


def _retrieval(app_db: Database, namespace_id: uuid.UUID) -> DbRetrieval:
    return DbRetrieval(app_db, namespace_id, TargetedRetriever(TopicService(TopicSettings())))


async def test_plan_raises_content_not_ready_when_no_document_is_indexed(
    app_db: Database, world: World
) -> None:
    col = await make_collection(app_db, world.ns_a, "c")
    await make_document(app_db, world.ns_a, col, "d", [PHOTO], indexed=False)

    with pytest.raises(ContentNotReady):
        await _retrieval(app_db, world.ns_a).plan(scope_of(world.ns_a, col), BUDGET)


async def test_plan_raises_content_not_ready_for_an_empty_collection(
    app_db: Database, world: World
) -> None:
    col = await make_collection(app_db, world.ns_a, "c")

    with pytest.raises(ContentNotReady):
        await _retrieval(app_db, world.ns_a).plan(scope_of(world.ns_a, col), BUDGET)


async def test_plan_returns_the_indexed_content(app_db: Database, world: World) -> None:
    col = await make_collection(app_db, world.ns_a, "c")
    await make_document(app_db, world.ns_a, col, "d", [PHOTO, DIGESTION])

    context = await _retrieval(app_db, world.ns_a).plan(scope_of(world.ns_a, col), BUDGET)

    assert len(context.chunks) == 2


async def test_plan_with_indexed_content_but_an_empty_path_selection_is_not_content_not_ready(
    app_db: Database, world: World
) -> None:
    col = await make_collection(app_db, world.ns_a, "c")
    await make_document(app_db, world.ns_a, col, "d", [PHOTO], path=[segment("unit-1", 0)])

    context = await _retrieval(app_db, world.ns_a).plan(
        scope_of(world.ns_a, col, path_prefix=("unit-9",)), BUDGET
    )

    assert context.chunks == ()


async def test_targeted_without_matches_returns_empty_context_not_content_not_ready(
    app_db: Database, world: World
) -> None:
    col = await make_collection(app_db, world.ns_a, "c")
    await make_document(app_db, world.ns_a, col, "d", [DIGESTION])
    topic = await make_topic(app_db, world.ns_a, col, PHOTO)  # nothing linked, nothing near

    context = await _retrieval(app_db, world.ns_a).targeted(
        scope_of(world.ns_a, col), [topic], BUDGET
    )

    assert context.chunks == ()


async def test_readiness_check_does_not_see_another_namespaces_indexed_documents(
    app_db: Database, world: World
) -> None:
    col_a = await make_collection(app_db, world.ns_a, "c")
    col_b = await make_collection(app_db, world.ns_b, "c")
    await make_document(app_db, world.ns_b, col_b, "d", [PHOTO])

    async with app_db.unit_of_work(ctx(world.ns_a)) as session:
        own = await RetrievalRepo().has_indexed_documents(session, world.ns_a, (col_a,))
        foreign = await RetrievalRepo().has_indexed_documents(session, world.ns_a, (col_b,))
    async with app_db.unit_of_work(ctx(world.ns_b)) as session:
        owner = await RetrievalRepo().has_indexed_documents(session, world.ns_b, (col_b,))
        cross = await RetrievalRepo().has_indexed_documents(session, world.ns_a, (col_b,))

    assert (own, foreign, owner, cross) == (False, False, True, False)
