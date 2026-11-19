"""``usable_topics`` against real Postgres: same verdicts as ``targeted`` at run time (B31)."""

import uuid
from collections.abc import Callable
from dataclasses import dataclass

import pytest
from sqlalchemy import text

from qumind.core.config import TopicSettings
from qumind.core.db.session import Database
from qumind.core.jobs.context import DbRetrieval
from qumind.core.retrieval.budget import TokenBudget
from qumind.core.retrieval.errors import NoUsableTopics
from qumind.core.retrieval.targeted import TargetedRetriever
from qumind.core.topics.repo import TopicRepo
from qumind.core.topics.service import TopicService
from tests.integration.retrieval.rig import ctx, make_collection, make_document, scope_of
from tests.integration.retrieval.test_targeted import PHOTO, PHOTO_TOPIC, RESPIRATION, make_topic
from tests.integration.seeding import owner_engine, seed_client_app, seed_namespace
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration

BUDGET = TokenBudget(max_tokens=10_000)


@dataclass(frozen=True, slots=True)
class Seeded:
    ns: uuid.UUID
    allowed: uuid.UUID
    live: uuid.UUID
    alias: uuid.UUID
    orphan: uuid.UUID
    outside: uuid.UUID
    unknown: uuid.UUID
    foreign: uuid.UUID


@pytest.fixture
async def seeded(app_db: Database, migrated_db: DbUrls) -> Seeded:
    async with owner_engine(migrated_db) as eng:
        app = await seed_client_app(eng, "a")
        ns = await seed_namespace(eng, app, "a")
        ns_b = await seed_namespace(eng, app, "b")
    allowed = await make_collection(app_db, ns, "allowed")
    other = await make_collection(app_db, ns, "other")
    foreign_col = await make_collection(app_db, ns_b, "c")
    await make_document(app_db, ns, allowed, "d", [PHOTO, RESPIRATION])
    await make_document(app_db, ns, other, "d2", [PHOTO + " lain"])
    await make_document(app_db, ns_b, foreign_col, "d3", [PHOTO])
    live = await make_topic(app_db, ns, allowed, PHOTO_TOPIC)
    outside = await make_topic(app_db, ns, other, PHOTO_TOPIC)
    foreign = await make_topic(app_db, ns_b, foreign_col, PHOTO_TOPIC)
    orphan = await make_topic(app_db, ns, allowed, RESPIRATION)
    async with app_db.unit_of_work(ctx(ns)) as session:
        await session.execute(
            text("UPDATE topic SET document_count = 0 WHERE id = :id"), {"id": orphan}
        )
    alias = uuid.uuid4()
    async with app_db.unit_of_work(ctx(ns)) as session:
        await TopicRepo().insert_alias(session, ns, old_topic_id=alias, canonical_topic_id=live)
    return Seeded(ns, allowed, live, alias, orphan, outside, uuid.uuid4(), foreign)


def _retrieval(app_db: Database, ns: uuid.UUID) -> DbRetrieval:
    return DbRetrieval(app_db, ns, TargetedRetriever(TopicService(TopicSettings())))


type Pick = Callable[[Seeded], list[uuid.UUID]]
CASES: dict[str, tuple[Pick, Pick, Pick]] = {
    "unknown": (lambda s: [s.unknown], lambda s: [], lambda s: [s.unknown]),
    "alias": (lambda s: [s.alias], lambda s: [s.live], lambda s: []),
    "orphaned": (lambda s: [s.orphan], lambda s: [], lambda s: [s.orphan]),
    "other-collection": (lambda s: [s.outside], lambda s: [], lambda s: [s.outside]),
    "other-namespace": (lambda s: [s.foreign], lambda s: [], lambda s: [s.foreign]),
    "partly-unknown": (
        lambda s: [s.live, s.unknown],
        lambda s: [s.live],
        lambda s: [s.unknown],
    ),
}


@pytest.mark.parametrize("case", CASES)
async def test_usable_topics_matches_run_time_predicate(
    app_db: Database, seeded: Seeded, case: str
) -> None:
    pick_requested, pick_canonical, pick_dropped = CASES[case]
    requested = pick_requested(seeded)
    scope = scope_of(seeded.ns, seeded.allowed)
    retrieval = _retrieval(app_db, seeded.ns)

    resolution = await retrieval.usable_topics(scope, requested)

    assert list(resolution.canonical) == pick_canonical(seeded)
    assert list(resolution.dropped) == pick_dropped(seeded)
    if resolution.canonical:
        context = await retrieval.targeted(scope, requested, BUDGET)
        assert context.metadata.dropped_topic_ids == resolution.dropped
    else:
        with pytest.raises(NoUsableTopics):
            await retrieval.targeted(scope, requested, BUDGET)
