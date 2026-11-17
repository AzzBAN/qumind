"""targeted retrieval against real Postgres, as the non-owner app role (plan P1-37)."""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass

import pytest
from sqlalchemy import text

from qumind.core.config import TopicSettings
from qumind.core.db.session import Database
from qumind.core.documents.errors import CollectionNotFound
from qumind.core.retrieval.budget import TokenBudget
from qumind.core.retrieval.errors import NoUsableTopics
from qumind.core.retrieval.schemas import RetrievalScope, RetrievedContext
from qumind.core.retrieval.targeted import TargetedRetriever
from qumind.core.retrieval.targeted_repo import TargetedRepo, nearest_statement
from qumind.core.topics.repo import TopicRepo
from qumind.core.topics.service import TopicService
from tests.integration.conftest import DbUrls
from tests.integration.retrieval.rig import (
    EMBEDDER,
    MODEL,
    OTHER_MODEL,
    ctx,
    make_collection,
    make_document,
    scope_of,
)
from tests.integration.seeding import owner_engine, seed_client_app, seed_namespace

pytestmark = pytest.mark.integration

BIG_BUDGET = TokenBudget(max_tokens=10_000)
TOPICS = TopicRepo()
REPO = TargetedRepo()
RETRIEVER = TargetedRetriever(TopicService(TopicSettings()))

PHOTO = "fotosintesis tumbuhan cahaya energi kimia"
RESPIRATION = "respirasi sel glukosa mitokondria energi"
DIGESTION = "sistem pencernaan lambung usus makanan"
PHOTO_TOPIC = "fotosintesis tumbuhan cahaya"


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


async def make_topic(
    app_db: Database,
    namespace_id: uuid.UUID,
    collection_id: uuid.UUID,
    label_text: str,
    *,
    linked: Sequence[uuid.UUID] = (),
    model: str = MODEL,
    counted: bool = True,
) -> uuid.UUID:
    """A topic whose vector is the embedding of ``label_text``, linked to ``linked`` chunks."""
    async with app_db.unit_of_work(ctx(namespace_id)) as session:
        topic_id = await TOPICS.insert(
            session,
            namespace_id,
            collection_id=collection_id,
            label=label_text,
            description=label_text,
            embedding=EMBEDDER.embed(label_text),
            embedding_model=model,
        )
        if linked:
            await TOPICS.link_chunks(session, namespace_id, topic_id, linked)
        if counted and linked:
            await TOPICS.refresh_document_counts(session, namespace_id, [topic_id])
        elif counted:  # a topic found by vector alone still counts as covered (not an orphan)
            await session.execute(
                text("UPDATE topic SET document_count = 1 WHERE id = :id"), {"id": topic_id}
            )
    return topic_id


async def retrieve(
    app_db: Database,
    scope: RetrievalScope,
    topic_ids: Sequence[uuid.UUID],
    budget: TokenBudget = BIG_BUDGET,
    retriever: TargetedRetriever = RETRIEVER,
) -> RetrievedContext:
    async with app_db.unit_of_work(ctx(scope.namespace_id)) as session:
        return await retriever.retrieve(session, scope, topic_ids, budget)


def texts_of(context: RetrievedContext) -> list[str]:
    return [chunk.text for chunk in context.chunks]


async def test_targeted_returns_only_linked_or_near_chunks(app_db: Database, world: World) -> None:
    col = await make_collection(app_db, world.ns_a, "c")
    doc = await make_document(app_db, world.ns_a, col, "d", [PHOTO, RESPIRATION, DIGESTION])
    # chunk 0 is near the topic's vector; chunk 2 is linked though far; chunk 1 is neither
    topic = await make_topic(app_db, world.ns_a, col, PHOTO_TOPIC, linked=[doc.chunk_ids[2]])

    context = await retrieve(app_db, scope_of(world.ns_a, col), [topic])

    assert texts_of(context) == [PHOTO, DIGESTION]
    assert context.metadata.strategy == "targeted"
    assert context.metadata.dropped_topic_ids == ()


async def test_targeted_dedupes_chunks_both_linked_and_near(app_db: Database, world: World) -> None:
    col = await make_collection(app_db, world.ns_a, "c")
    doc = await make_document(app_db, world.ns_a, col, "d", [PHOTO, DIGESTION])
    topic = await make_topic(app_db, world.ns_a, col, PHOTO_TOPIC, linked=[doc.chunk_ids[0]])

    context = await retrieve(app_db, scope_of(world.ns_a, col), [topic])

    assert texts_of(context) == [PHOTO]


async def test_targeted_respects_allow_list(app_db: Database, world: World) -> None:
    allowed = await make_collection(app_db, world.ns_a, "allowed")
    other = await make_collection(app_db, world.ns_a, "other")
    await make_document(app_db, world.ns_a, allowed, "d1", [PHOTO])
    other_doc = await make_document(app_db, world.ns_a, other, "d2", [PHOTO + " lain"])
    in_scope = await make_topic(app_db, world.ns_a, allowed, PHOTO_TOPIC)
    outside = await make_topic(
        app_db, world.ns_a, other, PHOTO_TOPIC, linked=[other_doc.chunk_ids[0]]
    )

    context = await retrieve(app_db, scope_of(world.ns_a, allowed), [in_scope, outside])

    assert texts_of(context) == [PHOTO]
    assert {c.collection_id for c in context.chunks} == {allowed}
    assert context.metadata.dropped_topic_ids == (outside,)


async def test_targeted_fails_when_every_topic_is_outside_the_allow_list(
    app_db: Database, world: World
) -> None:
    allowed = await make_collection(app_db, world.ns_a, "allowed")
    other = await make_collection(app_db, world.ns_a, "other")
    await make_document(app_db, world.ns_a, other, "d", [PHOTO])
    outside = await make_topic(app_db, world.ns_a, other, PHOTO_TOPIC)

    with pytest.raises(NoUsableTopics):
        await retrieve(app_db, scope_of(world.ns_a, allowed), [outside])


async def test_targeted_resolves_aliases(app_db: Database, world: World) -> None:
    col = await make_collection(app_db, world.ns_a, "c")
    await make_document(app_db, world.ns_a, col, "d", [PHOTO, DIGESTION])
    canonical = await make_topic(app_db, world.ns_a, col, PHOTO_TOPIC)
    merged_away = uuid.uuid4()
    async with app_db.unit_of_work(ctx(world.ns_a)) as session:
        await TOPICS.insert_alias(
            session, world.ns_a, old_topic_id=merged_away, canonical_topic_id=canonical
        )

    context = await retrieve(app_db, scope_of(world.ns_a, col), [merged_away])

    assert texts_of(context) == [PHOTO]
    assert context.metadata.dropped_topic_ids == ()


async def test_topic_from_other_namespace_treated_as_unknown(
    app_db: Database, world: World
) -> None:
    col_a = await make_collection(app_db, world.ns_a, "c")
    col_b = await make_collection(app_db, world.ns_b, "c")
    await make_document(app_db, world.ns_a, col_a, "d", [PHOTO])
    doc_b = await make_document(app_db, world.ns_b, col_b, "d", [PHOTO])
    mine = await make_topic(app_db, world.ns_a, col_a, PHOTO_TOPIC)
    foreign = await make_topic(app_db, world.ns_b, col_b, PHOTO_TOPIC, linked=[doc_b.chunk_ids[0]])

    context = await retrieve(app_db, scope_of(world.ns_a, col_a), [foreign, mine])
    with pytest.raises(NoUsableTopics):
        await retrieve(app_db, scope_of(world.ns_a, col_a), [foreign])

    assert texts_of(context) == [PHOTO]
    assert {c.document_id for c in context.chunks}.isdisjoint({doc_b.document_id})
    assert context.metadata.dropped_topic_ids == (foreign,)


async def test_targeted_drops_orphaned_topics_and_fails_when_only_orphans(
    app_db: Database, world: World
) -> None:
    col = await make_collection(app_db, world.ns_a, "c")
    await make_document(app_db, world.ns_a, col, "d", [PHOTO, RESPIRATION])
    live = await make_topic(app_db, world.ns_a, col, PHOTO_TOPIC)
    async with app_db.unit_of_work(ctx(world.ns_a)) as session:
        await session.execute(
            text("UPDATE topic SET document_count = 0 WHERE id <> :live"), {"live": live}
        )
    orphan = await make_topic(app_db, world.ns_a, col, RESPIRATION, counted=False)

    context = await retrieve(app_db, scope_of(world.ns_a, col), [orphan, live])
    with pytest.raises(NoUsableTopics):
        await retrieve(app_db, scope_of(world.ns_a, col), [orphan])

    assert texts_of(context) == [PHOTO]
    assert context.metadata.dropped_topic_ids == (orphan,)


async def test_targeted_never_mixes_embedding_models(app_db: Database, world: World) -> None:
    col = await make_collection(app_db, world.ns_a, "c")
    await make_document(app_db, world.ns_a, col, "old", [PHOTO], model=OTHER_MODEL)
    new = await make_document(app_db, world.ns_a, col, "new", [PHOTO + " baru"])
    topic = await make_topic(app_db, world.ns_a, col, PHOTO_TOPIC, linked=[new.chunk_ids[0]])
    other_model_topic = await make_topic(app_db, world.ns_a, col, PHOTO_TOPIC, model=OTHER_MODEL)

    active = await retrieve(app_db, scope_of(world.ns_a, col), [topic])
    other_topic_only = await retrieve(app_db, scope_of(world.ns_a, col), [other_model_topic])
    other_scope = await retrieve(
        app_db, scope_of(world.ns_a, col, model=OTHER_MODEL), [other_model_topic]
    )

    assert texts_of(active) == [PHOTO + " baru"]  # not the other model's identical text
    assert other_topic_only.chunks == ()  # its vector cannot seed a search over active chunks
    assert texts_of(other_scope) == [
        PHOTO
    ]  # the other model's topic searches only the other model's chunks


async def test_targeted_never_returns_chunks_of_unserved_versions(
    app_db: Database, world: World
) -> None:
    col = await make_collection(app_db, world.ns_a, "c")
    await make_document(app_db, world.ns_a, col, "pending", [PHOTO], indexed=False)
    topic = await make_topic(app_db, world.ns_a, col, PHOTO_TOPIC)

    context = await retrieve(app_db, scope_of(world.ns_a, col), [topic])

    assert context.chunks == ()


async def test_targeted_fits_the_budget_without_truncating(app_db: Database, world: World) -> None:
    col = await make_collection(app_db, world.ns_a, "c")
    doc = await make_document(
        app_db, world.ns_a, col, "d", [PHOTO, DIGESTION, RESPIRATION], token_count=10
    )
    topic = await make_topic(app_db, world.ns_a, col, PHOTO_TOPIC, linked=list(doc.chunk_ids))

    context = await retrieve(app_db, scope_of(world.ns_a, col), [topic], TokenBudget(max_tokens=25))

    assert context.metadata.token_count == 20
    assert len(context.chunks) == 2
    assert PHOTO in texts_of(context)  # the nearest chunk ranks first and is kept


async def test_targeted_orders_chunks_by_reading_order(app_db: Database, world: World) -> None:
    col = await make_collection(app_db, world.ns_a, "c")
    doc = await make_document(app_db, world.ns_a, col, "d", [DIGESTION, PHOTO, RESPIRATION])
    topic = await make_topic(app_db, world.ns_a, col, PHOTO_TOPIC, linked=list(doc.chunk_ids))

    context = await retrieve(app_db, scope_of(world.ns_a, col), [topic])

    assert [c.ordinal for c in context.chunks] == [0, 1, 2]


async def test_targeted_unknown_collection_is_not_found(app_db: Database, world: World) -> None:
    foreign = await make_collection(app_db, world.ns_b, "c")

    with pytest.raises(CollectionNotFound):
        await retrieve(app_db, scope_of(world.ns_a, foreign), [uuid.uuid4()])


# --- repo isolation ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Seeded:
    scope_a: RetrievalScope
    topic_a: uuid.UUID


@pytest.fixture
async def seeded(app_db: Database, world: World) -> Seeded:
    col = await make_collection(app_db, world.ns_a, "c")
    doc = await make_document(app_db, world.ns_a, col, "d", [PHOTO, DIGESTION])
    topic = await make_topic(app_db, world.ns_a, col, PHOTO_TOPIC, linked=[doc.chunk_ids[1]])
    return Seeded(scope_a=scope_of(world.ns_a, col), topic_a=topic)


@pytest.mark.parametrize("rls_namespace", ["a", "b"])
async def test_targeted_repo_cannot_read_another_namespace(
    app_db: Database, world: World, seeded: Seeded, rls_namespace: str
) -> None:
    # B's scope names A's collection and topic; under B's RLS context and under A's RLS
    # context alike, the explicit namespace filter alone must exclude A's rows.
    scope_b = scope_of(world.ns_b, *seeded.scope_a.collection_ids)
    rls = world.ns_a if rls_namespace == "a" else world.ns_b

    async with app_db.unit_of_work(ctx(rls)) as session:
        searchable = await REPO.searchable_topic_ids(session, scope_b, (seeded.topic_a,))
        linked = await REPO.linked_chunks(session, scope_b, seeded.topic_a, limit=10)
        near = await REPO.nearest_chunks(
            session, scope_b, seeded.topic_a, limit=10, max_distance=2.0
        )

    assert (searchable, linked, near) == ([], [], [])


async def test_targeted_repo_reads_own_namespace(app_db: Database, seeded: Seeded) -> None:
    async with app_db.unit_of_work(ctx(seeded.scope_a.namespace_id)) as session:
        searchable = await REPO.searchable_topic_ids(session, seeded.scope_a, (seeded.topic_a,))
        linked = await REPO.linked_chunks(session, seeded.scope_a, seeded.topic_a, limit=10)
        near = await REPO.nearest_chunks(
            session, seeded.scope_a, seeded.topic_a, limit=10, max_distance=0.5
        )

    assert searchable == [seeded.topic_a]
    assert [r.chunk.text for r in linked] == [DIGESTION]
    assert [r.chunk.text for r in near] == [PHOTO]
    assert near[0].distance is not None
    assert near[0].distance < 0.5


# --- B19: filters in the statement, iterative scan --------------------------------------


async def _force_ordered_index_path(session: object) -> None:
    # On a tiny test table the planner would rather btree-filter then sort. Turning sorts
    # off leaves only index paths that deliver ORDER BY distance, i.e. the HNSW index.
    execute = session.execute  # type: ignore[attr-defined]  # object stands in for AsyncSession
    await execute(text("SET LOCAL enable_sort = off"))
    await execute(text("SET LOCAL enable_seqscan = off"))


async def _bulk_documents(
    app_db: Database, namespace_id: uuid.UUID, collection_id: uuid.UUID, texts: list[str]
) -> None:
    await make_document(app_db, namespace_id, collection_id, "bulk", texts)


async def test_targeted_neighbour_query_plan_applies_filters_in_the_index_scan(
    app_db: Database, world: World, migrated_db: DbUrls
) -> None:
    col = await make_collection(app_db, world.ns_a, "c")
    await _bulk_documents(app_db, world.ns_a, col, [f"alpha beta x{i}" for i in range(300)])
    topic = await make_topic(app_db, world.ns_a, col, "alpha beta")
    async with owner_engine(migrated_db) as eng, eng.begin() as conn:
        await conn.execute(text("ANALYZE chunk"))
    scope = scope_of(world.ns_a, col)
    stmt = nearest_statement(scope, topic, limit=10, max_distance=0.5)
    sql = str(stmt.compile(compile_kwargs={"literal_binds": True}))

    async with app_db.unit_of_work(ctx(world.ns_a)) as session:
        await _force_ordered_index_path(session)
        await session.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
        plan = "\n".join((await session.execute(text("EXPLAIN " + sql))).scalars().all())

    assert "Index Scan using ix_chunk_embedding_hnsw" in plan
    assert "namespace_id" in plan
    assert "collection_id" in plan
    assert "embedding_model" in plan
    assert "Sort" not in plan


async def test_targeted_selective_allow_list_still_returns_k_rows(
    app_db: Database, world: World, migrated_db: DbUrls
) -> None:
    # B19: 400 chunks of "near" are all closer to the topic than the 20 of "far", so a plain
    # HNSW scan (ef_search candidates, all from "near") filters every candidate out.
    near = await make_collection(app_db, world.ns_a, "near")
    far = await make_collection(app_db, world.ns_a, "far")
    await _bulk_documents(app_db, world.ns_a, near, [f"alpha beta x{i}" for i in range(400)])
    await _bulk_documents(
        app_db, world.ns_a, far, [f"alpha beta gamma delta y{i}" for i in range(20)]
    )
    topic = await make_topic(app_db, world.ns_a, far, "alpha beta")
    async with owner_engine(migrated_db) as eng, eng.begin() as conn:
        await conn.execute(text("ANALYZE chunk"))
    k = 10

    async with app_db.unit_of_work(ctx(world.ns_a)) as session:
        await _force_ordered_index_path(session)
        rows = await REPO.nearest_chunks(
            session, scope_of(world.ns_a, far), topic, limit=k, max_distance=0.5
        )

    assert len(rows) == k
    assert {r.chunk.collection_id for r in rows} == {far}
