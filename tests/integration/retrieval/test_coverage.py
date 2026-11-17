"""coverage and planner retrieval against real Postgres, as the non-owner app role (P1-36)."""

import uuid
from collections.abc import Iterable
from dataclasses import dataclass

import pytest

from qumind.core.db.session import Database
from qumind.core.documents.errors import CollectionNotFound
from qumind.core.retrieval.budget import TokenBudget
from qumind.core.retrieval.coverage import CoverageRetriever
from qumind.core.retrieval.coverage_repo import CoverageRepo
from qumind.core.retrieval.planner import plan_scope_retrieval
from qumind.core.retrieval.schemas import RetrievalScope, RetrievedContext
from tests.integration.conftest import DbUrls
from tests.integration.retrieval.rig import (
    OTHER_MODEL,
    Doc,
    ctx,
    make_collection,
    make_document,
    scope_of,
    segment,
)
from tests.integration.retrieval.topic_rig import alias, make_topic
from tests.integration.seeding import owner_engine, seed_client_app, seed_namespace

pytestmark = pytest.mark.integration

MIN_TOKENS = 20
RETRIEVER = CoverageRetriever(min_group_tokens=MIN_TOKENS)
REPO = CoverageRepo()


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


async def cover(
    app_db: Database,
    scope: RetrievalScope,
    budget: int,
    *,
    recent: Iterable[uuid.UUID] = (),
    max_groups: int | None = None,
) -> RetrievedContext:
    async with app_db.unit_of_work(ctx(scope.namespace_id)) as session:
        return await RETRIEVER.retrieve(
            session, scope, TokenBudget(budget), recent_topic_ids=recent, max_groups=max_groups
        )


async def chapter(
    app_db: Database, ns: uuid.UUID, col: uuid.UUID, key: str, order: int, texts: list[str]
) -> Doc:
    return await make_document(
        app_db, ns, col, f"{key}-doc", texts, path=[segment(key, order)], token_count=10
    )


def texts_of(context: RetrievedContext) -> list[str]:
    return [chunk.text for chunk in context.chunks]


# --- groups and rotation ----------------------------------------------------------------


async def test_coverage_includes_every_top_level_group(app_db: Database, world: World) -> None:
    col = await make_collection(app_db, world.ns_a, "col")
    for order, key in enumerate(["ch1", "ch2", "ch3"]):
        await chapter(app_db, world.ns_a, col, key, order, [f"{key}-{i}" for i in range(20)])

    context = await cover(app_db, scope_of(world.ns_a, col), 120)

    assert {c.path_keys[0] for c in context.chunks} == {"ch1", "ch2", "ch3"}
    assert context.metadata.strategy == "coverage"
    assert context.metadata.uncovered_group_keys == ()
    assert context.metadata.token_count <= 120


async def test_coverage_rotates_away_from_recent_topics(app_db: Database, world: World) -> None:
    col = await make_collection(app_db, world.ns_a, "col")
    doc = await chapter(app_db, world.ns_a, col, "ch1", 1, ["old-topic-chunk", "fresh-topic-chunk"])
    old = await make_topic(app_db, world.ns_a, col, "old", {doc.chunk_ids[0]: 0.9})
    await make_topic(app_db, world.ns_a, col, "fresh", {doc.chunk_ids[1]: 0.2})

    context = await cover(app_db, scope_of(world.ns_a, col), 10, recent=[old])

    assert texts_of(context) == ["fresh-topic-chunk"]


async def test_coverage_falls_back_when_all_topics_recent(app_db: Database, world: World) -> None:
    col = await make_collection(app_db, world.ns_a, "col")
    doc = await chapter(app_db, world.ns_a, col, "ch1", 1, ["best", "weaker"])
    first = await make_topic(app_db, world.ns_a, col, "first", {doc.chunk_ids[0]: 0.9})
    second = await make_topic(app_db, world.ns_a, col, "second", {doc.chunk_ids[1]: 0.2})

    context = await cover(app_db, scope_of(world.ns_a, col), 10, recent=[first, second])

    assert texts_of(context) == ["best"]


async def test_coverage_resolves_merged_away_recent_topic_ids(
    app_db: Database, world: World
) -> None:
    col = await make_collection(app_db, world.ns_a, "col")
    doc = await chapter(app_db, world.ns_a, col, "ch1", 1, ["canonical-chunk", "fresh-chunk"])
    canonical = await make_topic(app_db, world.ns_a, col, "canonical", {doc.chunk_ids[0]: 0.9})
    await make_topic(app_db, world.ns_a, col, "fresh", {doc.chunk_ids[1]: 0.2})
    merged_away = uuid.uuid4()
    await alias(app_db, world.ns_a, merged_away, canonical)

    context = await cover(app_db, scope_of(world.ns_a, col), 10, recent=[merged_away])

    assert texts_of(context) == ["fresh-chunk"]


async def test_coverage_reports_uncovered_groups_when_overflowing(
    app_db: Database, world: World
) -> None:
    col = await make_collection(app_db, world.ns_a, "col")
    for order, key in enumerate(["ch1", "ch2", "ch3", "ch4"]):
        await chapter(app_db, world.ns_a, col, key, order, [f"{key}-{i}" for i in range(5)])

    context = await cover(app_db, scope_of(world.ns_a, col), 40)

    assert context.metadata.uncovered_group_keys == ("ch3", "ch4")
    assert {c.path_keys[0] for c in context.chunks} == {"ch1", "ch2"}


async def test_coverage_prefers_groups_with_fresh_topics_when_overflowing(
    app_db: Database, world: World
) -> None:
    col = await make_collection(app_db, world.ns_a, "col")
    docs = {
        key: await chapter(app_db, world.ns_a, col, key, order, [f"{key}-{i}" for i in range(5)])
        for order, key in enumerate(["ch1", "ch2", "ch3"])
    }
    used = await make_topic(app_db, world.ns_a, col, "used", {docs["ch1"].chunk_ids[0]: 0.5})
    for key in ("ch2", "ch3"):
        await make_topic(app_db, world.ns_a, col, key, {docs[key].chunk_ids[0]: 0.5})

    context = await cover(app_db, scope_of(world.ns_a, col), 40, recent=[used])

    assert context.metadata.uncovered_group_keys == ("ch1",)


# --- allow-list, budget, versions -------------------------------------------------------


async def test_coverage_respects_allow_list_and_budget(app_db: Database, world: World) -> None:
    allowed = await make_collection(app_db, world.ns_a, "allowed")
    other = await make_collection(app_db, world.ns_a, "other")
    for order, key in enumerate(["ch1", "ch2"]):
        await chapter(app_db, world.ns_a, allowed, key, order, [f"in-{key}-{i}" for i in range(10)])
    await chapter(app_db, world.ns_a, other, "ch9", 9, [f"out-{i}" for i in range(10)])

    context = await cover(app_db, scope_of(world.ns_a, allowed), 60)

    assert {c.collection_id for c in context.chunks} == {allowed}
    assert all(text.startswith("in-") for text in texts_of(context))
    assert context.metadata.token_count <= 60


async def test_coverage_returns_chunks_in_collection_then_path_order(
    app_db: Database, world: World
) -> None:
    first = await make_collection(app_db, world.ns_a, "first")
    second = await make_collection(app_db, world.ns_a, "second")
    await chapter(app_db, world.ns_a, first, "late", 2, ["first-late"])
    await chapter(app_db, world.ns_a, first, "early", 1, ["first-early"])
    await chapter(app_db, world.ns_a, second, "only", 1, ["second-only"])

    context = await cover(app_db, scope_of(world.ns_a, second, first), 1000)

    assert texts_of(context) == ["second-only", "first-early", "first-late"]


async def test_coverage_ignores_other_embedding_models_and_unserved_versions(
    app_db: Database, world: World
) -> None:
    col = await make_collection(app_db, world.ns_a, "col")
    await chapter(app_db, world.ns_a, col, "ch1", 1, ["served"])
    await make_document(app_db, world.ns_a, col, "wrong-model", ["other model"], model=OTHER_MODEL)
    await make_document(app_db, world.ns_a, col, "pending", ["not indexed"], indexed=False)

    context = await cover(app_db, scope_of(world.ns_a, col), 1000)

    assert texts_of(context) == ["served"]


async def test_coverage_unknown_collection_is_not_found(app_db: Database, world: World) -> None:
    col = await make_collection(app_db, world.ns_a, "col")

    with pytest.raises(CollectionNotFound):
        await cover(app_db, scope_of(world.ns_a, col, uuid.uuid4()), 100)


async def test_coverage_of_empty_collection_returns_nothing(app_db: Database, world: World) -> None:
    col = await make_collection(app_db, world.ns_a, "col")

    context = await cover(app_db, scope_of(world.ns_a, col), 100)

    assert context.chunks == ()
    assert context.metadata.uncovered_group_keys == ()


# --- isolation --------------------------------------------------------------------------


async def test_coverage_cannot_read_another_namespace(app_db: Database, world: World) -> None:
    col_b = await make_collection(app_db, world.ns_b, "col")
    doc_b = await chapter(app_db, world.ns_b, col_b, "ch1", 1, ["secret"])
    topic_b = await make_topic(app_db, world.ns_b, col_b, "t", {doc_b.chunk_ids[0]: 0.5})
    await make_collection(app_db, world.ns_a, "col")

    with pytest.raises(CollectionNotFound):
        await cover(app_db, scope_of(world.ns_a, col_b), 100, recent=[topic_b])


async def test_coverage_repo_isolates_candidates_links_and_chunks_by_namespace(
    app_db: Database, world: World
) -> None:
    col_b = await make_collection(app_db, world.ns_b, "col")
    doc_b = await chapter(app_db, world.ns_b, col_b, "ch1", 1, ["secret"])
    await make_topic(app_db, world.ns_b, col_b, "t", {doc_b.chunk_ids[0]: 0.5})
    # ns_a asks for ns_b's collection and chunk IDs under its own namespace and RLS context.
    probe = scope_of(world.ns_a, col_b)

    async with app_db.unit_of_work(ctx(world.ns_a)) as session:
        candidates = await REPO.list_candidates(session, probe)
        links = await REPO.list_topic_links(session, probe)
        chunks = await REPO.load_chunks(session, probe, doc_b.chunk_ids)

    assert (candidates, links, chunks) == ([], [], [])


async def test_coverage_repo_ignores_topics_without_live_documents(
    app_db: Database, world: World
) -> None:
    col = await make_collection(app_db, world.ns_a, "col")
    doc = await chapter(app_db, world.ns_a, col, "ch1", 1, ["a"])
    await make_topic(app_db, world.ns_a, col, "orphan", {})
    await make_topic(app_db, world.ns_a, col, "live", {doc.chunk_ids[0]: 0.5})

    async with app_db.unit_of_work(ctx(world.ns_a)) as session:
        links = await REPO.list_topic_links(session, scope_of(world.ns_a, col))

    assert [link.chunk_id for link in links] == [doc.chunk_ids[0]]


# --- planner ----------------------------------------------------------------------------


async def plan(app_db: Database, scope: RetrievalScope, budget: int) -> RetrievedContext:
    async with app_db.unit_of_work(ctx(scope.namespace_id)) as session:
        return await plan_scope_retrieval(session, scope, TokenBudget(budget), coverage=RETRIEVER)


async def test_planner_selects_full_scope_when_fits(app_db: Database, world: World) -> None:
    col = await make_collection(app_db, world.ns_a, "col")
    await chapter(app_db, world.ns_a, col, "ch1", 1, ["a", "b"])

    context = await plan(app_db, scope_of(world.ns_a, col), 100)

    assert context.metadata.strategy == "full_scope"
    assert texts_of(context) == ["a", "b"]


async def test_planner_falls_back_to_coverage_when_scope_too_large(
    app_db: Database, world: World
) -> None:
    col = await make_collection(app_db, world.ns_a, "col")
    for order, key in enumerate(["ch1", "ch2"]):
        await chapter(app_db, world.ns_a, col, key, order, [f"{key}-{i}" for i in range(10)])

    context = await plan(app_db, scope_of(world.ns_a, col), 60)

    assert context.metadata.strategy == "coverage"
    assert {c.path_keys[0] for c in context.chunks} == {"ch1", "ch2"}


async def test_planner_unknown_collection_is_not_found(app_db: Database, world: World) -> None:
    with pytest.raises(CollectionNotFound):
        await plan(app_db, scope_of(world.ns_a, uuid.uuid4()), 100)
