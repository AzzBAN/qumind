"""Topic merge per collection, aliases, and resolution (spec §6.5 step 5, plan P1-33, B20)."""

import asyncio
import math
import uuid

import pytest

from qumind.core.db.session import Database
from qumind.core.llm.errors import EmbeddingDimensionMismatch
from qumind.core.topics.errors import InvalidTopicMerge, NonFiniteTopicEmbedding, TopicNotFound
from qumind.core.topics.schemas import TopicCandidate
from tests.integration.conftest import DbUrls
from tests.integration.seeding import owner_engine, seed_client_app, seed_namespace
from tests.integration.topics.rig import (
    DIGESTION,
    OTHER_MODEL,
    PHOTOSYNTHESIS,
    PHOTOSYNTHESIS_REWORDED,
    RESPIRATION,
    TECTONICS,
    aliases,
    candidate,
    ctx,
    links,
    make_document,
    merge,
    service,
    topic_rows,
    topics,
)

pytestmark = pytest.mark.integration


@pytest.fixture
async def ns(migrated_db: DbUrls) -> uuid.UUID:
    async with owner_engine(migrated_db) as eng:
        return await seed_namespace(eng, await seed_client_app(eng, "a"), "a")


async def _merge_topics(
    app_db: Database, ns: uuid.UUID, source: uuid.UUID, target: uuid.UUID
) -> None:
    async with app_db.unit_of_work(ctx(ns)) as session:
        await service().merge_topics(session, ns, source_topic_id=source, target_topic_id=target)


async def _three_topics(app_db: Database, ns: uuid.UUID) -> tuple[uuid.UUID, ...]:
    """Photosynthesis, respiration, digestion topics of document ``d1`` in collection ``col``."""
    doc = await make_document(app_db, ns, "d1")
    result = await merge(
        app_db,
        doc,
        topics(
            candidate(PHOTOSYNTHESIS, (0,)),
            candidate(RESPIRATION, (1,)),
            candidate(DIGESTION, (2,)),
        ),
    )
    return (*result.topic_ids, doc.collection_id)


# --- merge --------------------------------------------------------------------------


async def test_same_concept_in_two_documents_merges(app_db: Database, ns: uuid.UUID) -> None:
    doc1 = await make_document(app_db, ns, "d1")
    doc2 = await make_document(app_db, ns, "d2")

    first = await merge(
        app_db, doc1, topics(candidate(PHOTOSYNTHESIS), candidate(RESPIRATION, (1,)))
    )
    second = await merge(app_db, doc2, topics(candidate(PHOTOSYNTHESIS_REWORDED)))

    rows = await topic_rows(app_db, ns)
    assert second.topic_ids == (first.topic_ids[0],)
    assert (second.created_count, second.linked_count) == (0, 1)
    # Topics created in one transaction share created_at, so compare without row order.
    assert sorted((label, count) for _, label, count, _ in rows) == [
        ("Fotosintesis", 2),
        ("Respirasi sel", 1),
    ]
    linked = await links(app_db, ns, first.topic_ids[0])
    assert set(linked) == {doc1.chunk_ids[0], doc2.chunk_ids[0]}


async def test_distinct_concepts_stay_separate(app_db: Database, ns: uuid.UUID) -> None:
    doc1 = await make_document(app_db, ns, "d1")
    doc2 = await make_document(app_db, ns, "d2")

    first = await merge(app_db, doc1, topics(candidate(PHOTOSYNTHESIS), candidate(DIGESTION, (2,))))
    second = await merge(app_db, doc2, topics(candidate(RESPIRATION, (1,)), candidate(TECTONICS)))

    rows = await topic_rows(app_db, ns)
    assert len(set(first.topic_ids) | set(second.topic_ids)) == 4
    assert second.created_count == 2
    assert [count for _, _, count, _ in rows] == [1, 1, 1, 1]


async def test_same_concept_twice_in_one_document_counts_the_document_once(
    app_db: Database, ns: uuid.UUID
) -> None:
    doc = await make_document(app_db, ns, "d1")

    result = await merge(
        app_db,
        doc,
        topics(candidate(PHOTOSYNTHESIS, (0,)), candidate(PHOTOSYNTHESIS_REWORDED, (1,))),
    )

    rows = await topic_rows(app_db, ns)
    assert result.topic_ids[0] == result.topic_ids[1]
    assert [(label, count) for _, label, count, _ in rows] == [("Fotosintesis", 1)]
    assert set(await links(app_db, ns, result.topic_ids[0])) == {doc.chunk_ids[0], doc.chunk_ids[1]}


async def test_link_weight_is_chunk_similarity_to_the_topic(
    app_db: Database, ns: uuid.UUID
) -> None:
    doc = await make_document(app_db, ns, "d1")

    result = await merge(app_db, doc, topics(candidate(PHOTOSYNTHESIS, (0, 1, 2))))

    weights = await links(app_db, ns, result.topic_ids[0])
    on_topic, off_topic = weights[doc.chunk_ids[0]], weights[doc.chunk_ids[2]]
    assert all(0.0 <= w <= 1.0 for w in weights.values())
    assert on_topic > off_topic


async def test_merge_never_matches_a_topic_of_another_embedding_model(
    app_db: Database, ns: uuid.UUID
) -> None:
    doc1 = await make_document(app_db, ns, "d1")
    doc2 = await make_document(app_db, ns, "d2", model=OTHER_MODEL)

    first = await merge(app_db, doc1, topics(candidate(PHOTOSYNTHESIS)))
    second = await merge(app_db, doc2, topics(candidate(PHOTOSYNTHESIS), model=OTHER_MODEL))

    rows = await topic_rows(app_db, ns)
    assert first.topic_ids != second.topic_ids
    assert sorted(model for *_, model in rows) == sorted(["fake-embedder-a", OTHER_MODEL])


async def test_merge_stays_within_one_collection(app_db: Database, ns: uuid.UUID) -> None:
    doc1 = await make_document(app_db, ns, "d1", collection_key="c1")
    doc2 = await make_document(app_db, ns, "d2", collection_key="c2")

    first = await merge(app_db, doc1, topics(candidate(PHOTOSYNTHESIS)))
    second = await merge(app_db, doc2, topics(candidate(PHOTOSYNTHESIS)))

    assert first.topic_ids != second.topic_ids
    assert second.created_count == 1


async def test_merge_folds_existing_duplicates_into_the_established_topic(
    app_db: Database, ns: uuid.UUID
) -> None:
    # A strict threshold kept two wordings apart; after lowering it, the next document that
    # matches both folds them together and the younger ID becomes an alias.
    doc1 = await make_document(app_db, ns, "d1")
    doc2 = await make_document(app_db, ns, "d2")
    doc3 = await make_document(app_db, ns, "d3")
    older = await merge(
        app_db, doc1, topics(candidate(PHOTOSYNTHESIS)), topic_service=service(0.99)
    )
    younger = await merge(
        app_db, doc2, topics(candidate(PHOTOSYNTHESIS_REWORDED)), topic_service=service(0.99)
    )

    result = await merge(
        app_db, doc3, topics(candidate(PHOTOSYNTHESIS)), topic_service=service(0.85)
    )

    survivor, folded = older.topic_ids[0], younger.topic_ids[0]
    rows = await topic_rows(app_db, ns)
    assert result.topic_ids == (survivor,)
    assert result.folded_count == 1
    assert [(tid, count) for tid, _, count, _ in rows] == [(survivor, 3)]
    assert await aliases(app_db, ns) == {folded: survivor}
    assert set(await links(app_db, ns, survivor)) == {
        doc1.chunk_ids[0],
        doc2.chunk_ids[0],
        doc3.chunk_ids[0],
    }


async def test_concurrent_indexing_creates_no_duplicate_topics(
    app_db: Database, ns: uuid.UUID
) -> None:
    doc1 = await make_document(app_db, ns, "d1")
    doc2 = await make_document(app_db, ns, "d2")
    both_open = asyncio.Barrier(2)

    async def index(doc_index: int) -> None:
        doc = (doc1, doc2)[doc_index]
        concept = (PHOTOSYNTHESIS, PHOTOSYNTHESIS_REWORDED)[doc_index]
        async with app_db.unit_of_work(ctx(ns)) as session:
            await both_open.wait()  # both transactions are open before either merges
            await service().merge_document_topics(
                session,
                ns,
                collection_id=doc.collection_id,
                document_id=doc.document_id,
                topics=topics(candidate(concept), candidate(RESPIRATION, (1,))),
                chunk_ids=doc.chunk_ids,
            )

    await asyncio.gather(index(0), index(1))

    # Whichever transaction takes the collection lock first creates each topic; the other
    # waits, then sees it committed and links to it.
    rows = await topic_rows(app_db, ns)
    assert sorted(count for _, _, count, _ in rows) == [2, 2]
    assert len(rows) == 2


# --- document links and counts --------------------------------------------------------


async def test_remerging_a_document_replaces_its_links_and_recounts(
    app_db: Database, ns: uuid.UUID
) -> None:
    doc = await make_document(app_db, ns, "d1")
    first = await merge(app_db, doc, topics(candidate(PHOTOSYNTHESIS)))

    second = await merge(app_db, doc, topics(candidate(RESPIRATION, (1,))))

    rows = {tid: count for tid, _, count, _ in await topic_rows(app_db, ns)}
    assert rows == {first.topic_ids[0]: 0, second.topic_ids[0]: 1}
    assert await links(app_db, ns, first.topic_ids[0]) == {}


async def test_detach_document_removes_its_links_and_recounts(
    app_db: Database, ns: uuid.UUID
) -> None:
    doc1 = await make_document(app_db, ns, "d1")
    doc2 = await make_document(app_db, ns, "d2")
    shared = (await merge(app_db, doc1, topics(candidate(PHOTOSYNTHESIS)))).topic_ids[0]
    await merge(app_db, doc2, topics(candidate(PHOTOSYNTHESIS_REWORDED)))

    async with app_db.unit_of_work(ctx(ns)) as session:
        detached = await service().detach_document(
            session, ns, collection_id=doc1.collection_id, document_id=doc1.document_id
        )

    rows = {tid: count for tid, _, count, _ in await topic_rows(app_db, ns)}
    assert detached == 1
    assert rows == {shared: 1}
    assert set(await links(app_db, ns, shared)) == {doc2.chunk_ids[0]}


# --- aliases and resolution -----------------------------------------------------------


async def test_alias_resolves_to_canonical(app_db: Database, ns: uuid.UUID) -> None:
    photosynthesis, respiration, _, collection_id = await _three_topics(app_db, ns)
    unknown = uuid.uuid4()

    await _merge_topics(app_db, ns, photosynthesis, respiration)
    async with app_db.unit_of_work(ctx(ns)) as session:
        resolution = await service().resolve_topic_ids(
            session, ns, [photosynthesis, respiration, unknown], collection_ids=[collection_id]
        )

    assert dict(resolution.canonical_ids) == {
        photosynthesis: respiration,
        respiration: respiration,
    }
    assert resolution.unknown_ids == (unknown,)
    rows = {tid: count for tid, _, count, _ in await topic_rows(app_db, ns)}
    assert photosynthesis not in rows
    assert rows[respiration] == 1


async def test_alias_chain_collapses_on_second_merge(app_db: Database, ns: uuid.UUID) -> None:
    a, b, c, collection_id = await _three_topics(app_db, ns)

    await _merge_topics(app_db, ns, a, b)
    await _merge_topics(app_db, ns, b, c)

    assert await aliases(app_db, ns) == {a: c, b: c}
    async with app_db.unit_of_work(ctx(ns)) as session:
        resolution = await service().resolve_topic_ids(
            session, ns, [a, b, c], collection_ids=[collection_id]
        )
    assert dict(resolution.canonical_ids) == {a: c, b: c, c: c}


async def test_resolve_treats_topics_outside_the_allow_list_as_unknown(
    app_db: Database, ns: uuid.UUID
) -> None:
    doc1 = await make_document(app_db, ns, "d1", collection_key="c1")
    doc2 = await make_document(app_db, ns, "d2", collection_key="c2")
    topic_id = (await merge(app_db, doc1, topics(candidate(PHOTOSYNTHESIS)))).topic_ids[0]
    other = (await merge(app_db, doc2, topics(candidate(RESPIRATION, (1,))))).topic_ids[0]

    async with app_db.unit_of_work(ctx(ns)) as session:
        resolution = await service().resolve_topic_ids(
            session, ns, [topic_id, other], collection_ids=[doc2.collection_id]
        )

    assert dict(resolution.canonical_ids) == {other: other}
    assert resolution.unknown_ids == (topic_id,)


async def test_resolve_reports_orphaned_topics(app_db: Database, ns: uuid.UUID) -> None:
    doc = await make_document(app_db, ns, "d1")
    orphan = (await merge(app_db, doc, topics(candidate(PHOTOSYNTHESIS)))).topic_ids[0]
    live = (await merge(app_db, doc, topics(candidate(RESPIRATION, (1,))))).topic_ids[0]

    async with app_db.unit_of_work(ctx(ns)) as session:
        resolution = await service().resolve_topic_ids(
            session, ns, [orphan, live], collection_ids=[doc.collection_id]
        )

    assert resolution.orphaned_ids == frozenset({orphan})
    assert dict(resolution.canonical_ids) == {orphan: orphan, live: live}


async def test_resolve_with_empty_allow_list_knows_nothing(app_db: Database, ns: uuid.UUID) -> None:
    topic_id = (await _three_topics(app_db, ns))[0]

    async with app_db.unit_of_work(ctx(ns)) as session:
        resolution = await service().resolve_topic_ids(session, ns, [topic_id], collection_ids=[])

    assert (dict(resolution.canonical_ids), resolution.unknown_ids) == ({}, (topic_id,))


# --- rejected merges and invalid input ------------------------------------------------


async def test_merge_topics_rejects_a_topic_merged_into_itself(
    app_db: Database, ns: uuid.UUID
) -> None:
    a = (await _three_topics(app_db, ns))[0]

    with pytest.raises(InvalidTopicMerge):
        await _merge_topics(app_db, ns, a, a)


async def test_merge_topics_rejects_topics_of_different_collections(
    app_db: Database, ns: uuid.UUID
) -> None:
    doc1 = await make_document(app_db, ns, "d1", collection_key="c1")
    doc2 = await make_document(app_db, ns, "d2", collection_key="c2")
    a = (await merge(app_db, doc1, topics(candidate(PHOTOSYNTHESIS)))).topic_ids[0]
    b = (await merge(app_db, doc2, topics(candidate(RESPIRATION, (1,))))).topic_ids[0]

    with pytest.raises(InvalidTopicMerge):
        await _merge_topics(app_db, ns, a, b)


async def test_merge_topics_rejects_unknown_topics(app_db: Database, ns: uuid.UUID) -> None:
    a = (await _three_topics(app_db, ns))[0]

    with pytest.raises(TopicNotFound):
        await _merge_topics(app_db, ns, uuid.uuid4(), a)
    with pytest.raises(TopicNotFound):
        await _merge_topics(app_db, ns, a, uuid.uuid4())


async def test_merge_rejects_a_wrong_size_embedding_before_writing(
    app_db: Database, ns: uuid.UUID
) -> None:
    doc = await make_document(app_db, ns, "d1")
    bad = TopicCandidate(label="x", description="y", embedding=(1.0, 0.0), chunk_ordinals=(0,))

    with pytest.raises(EmbeddingDimensionMismatch):
        await merge(app_db, doc, topics(bad))

    assert await topic_rows(app_db, ns) == []


async def test_merge_rejects_a_non_finite_embedding_before_writing(
    app_db: Database, ns: uuid.UUID
) -> None:
    doc = await make_document(app_db, ns, "d1")
    vector = list(candidate(PHOTOSYNTHESIS).embedding)
    vector[3] = math.nan
    bad = TopicCandidate(label="x", description="y", embedding=tuple(vector), chunk_ordinals=(0,))

    with pytest.raises(NonFiniteTopicEmbedding):
        await merge(app_db, doc, topics(bad))

    assert await topic_rows(app_db, ns) == []
