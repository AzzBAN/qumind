"""TopicRepo namespace isolation: read, update, delete (plan P1-33, isolation rules).

Each case runs twice: under B's RLS context with B's namespace id (RLS and the repo filter
both exclude A's rows), and under A's RLS context with B's namespace id (the explicit
``namespace_id`` filter alone excludes them).
"""

import uuid
from dataclasses import dataclass

import pytest
from sqlalchemy.exc import DBAPIError

from qumind.core.db.session import Database
from qumind.core.topics.errors import TopicNotFound
from qumind.core.topics.repo import TopicRepo
from qumind.core.topics.service import TopicService
from tests.integration.conftest import DbUrls
from tests.integration.seeding import owner_engine, seed_client_app, seed_namespace
from tests.integration.topics.rig import (
    MODEL,
    PHOTOSYNTHESIS,
    RESPIRATION,
    Doc,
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

REPO = TopicRepo()


@dataclass(frozen=True, slots=True)
class Seeded:
    ns_a: uuid.UUID
    ns_b: uuid.UUID
    doc: Doc  # in namespace A
    topic_id: uuid.UUID  # canonical, linked to doc chunk 0
    old_topic_id: uuid.UUID  # alias of topic_id


@pytest.fixture
async def seeded(migrated_db: DbUrls, app_db: Database) -> Seeded:
    async with owner_engine(migrated_db) as eng:
        app = await seed_client_app(eng, "a")
        ns_a = await seed_namespace(eng, app, "a")
        ns_b = await seed_namespace(eng, app, "b")
    doc = await make_document(app_db, ns_a, "d1")
    first = await merge(
        app_db, doc, topics(candidate(PHOTOSYNTHESIS), candidate(RESPIRATION, (1,)))
    )
    old, canonical = first.topic_ids
    async with app_db.unit_of_work(ctx(ns_a)) as session:
        await service().merge_topics(session, ns_a, source_topic_id=old, target_topic_id=canonical)
    return Seeded(ns_a, ns_b, doc, canonical, old)


def _contexts(s: Seeded) -> list[uuid.UUID]:
    """RLS contexts to run B's calls under: B's own, then A's (filter-only)."""
    return [s.ns_b, s.ns_a]


async def _state(app_db: Database, s: Seeded) -> tuple[object, ...]:
    return (
        await topic_rows(app_db, s.ns_a),
        await links(app_db, s.ns_a, s.topic_id),
        await aliases(app_db, s.ns_a),
    )


# --- read -----------------------------------------------------------------------------


async def test_topic_repo_cannot_read_another_namespaces_topics(
    app_db: Database, seeded: Seeded
) -> None:
    probe = candidate(RESPIRATION).embedding
    seen = []
    for context in _contexts(seeded):
        async with app_db.unit_of_work(ctx(context)) as session:
            seen.append(
                (
                    await REPO.get(session, seeded.ns_b, seeded.topic_id),
                    await REPO.find_within_distance(
                        session,
                        seeded.ns_b,
                        collection_id=seeded.doc.collection_id,
                        embedding_model=MODEL,
                        embedding=probe,
                        max_distance=2.0,
                    ),
                    await REPO.resolve(
                        session,
                        seeded.ns_b,
                        [seeded.topic_id, seeded.old_topic_id],
                        collection_ids=[seeded.doc.collection_id],
                    ),
                    await REPO.topic_ids_for_document(session, seeded.ns_b, seeded.doc.document_id),
                    await REPO.chunk_ids_for_topic(session, seeded.ns_b, seeded.topic_id),
                )
            )

    assert seen == [(None, [], [], [], [])] * 2
    async with app_db.unit_of_work(ctx(seeded.ns_a)) as session:
        own = await REPO.get(session, seeded.ns_a, seeded.topic_id)
    assert own is not None


async def test_merge_in_one_namespace_never_matches_another_namespaces_topic(
    app_db: Database, seeded: Seeded
) -> None:
    doc_b = await make_document(app_db, seeded.ns_b, "d1")

    result = await merge(app_db, doc_b, topics(candidate(RESPIRATION, (1,))))

    assert result.created_count == 1
    assert result.topic_ids != (seeded.topic_id,)
    assert [label for _, label, _, _ in await topic_rows(app_db, seeded.ns_b)] == ["Respirasi sel"]


async def test_resolve_never_returns_another_namespaces_topics(
    app_db: Database, seeded: Seeded
) -> None:
    async with app_db.unit_of_work(ctx(seeded.ns_b)) as session:
        resolution = await TopicService.resolve_topic_ids(
            service(),
            session,
            seeded.ns_b,
            [seeded.topic_id, seeded.old_topic_id],
            collection_ids=[seeded.doc.collection_id],
        )

    assert dict(resolution.canonical_ids) == {}
    assert resolution.unknown_ids == (seeded.topic_id, seeded.old_topic_id)


# --- update ---------------------------------------------------------------------------


async def test_topic_repo_cannot_update_another_namespaces_rows(
    app_db: Database, seeded: Seeded
) -> None:
    before = await _state(app_db, seeded)
    counts = []
    for context in _contexts(seeded):
        async with app_db.unit_of_work(ctx(context)) as session:
            counts.append(
                (
                    await REPO.link_chunks(
                        session, seeded.ns_b, seeded.topic_id, list(seeded.doc.chunk_ids.values())
                    ),
                    await REPO.refresh_document_counts(session, seeded.ns_b, [seeded.topic_id]),
                    await REPO.repoint_aliases(
                        session,
                        seeded.ns_b,
                        from_topic_id=seeded.topic_id,
                        to_topic_id=uuid.uuid4(),
                    ),
                )
            )

    assert counts == [(0, 0, 0)] * 2
    assert await _state(app_db, seeded) == before


async def test_topic_repo_cannot_write_rows_into_another_namespace(
    app_db: Database, seeded: Seeded
) -> None:
    with pytest.raises(DBAPIError, match="row-level security"):
        async with app_db.unit_of_work(ctx(seeded.ns_b)) as session:
            await REPO.insert(
                session,
                seeded.ns_a,
                collection_id=seeded.doc.collection_id,
                label="x",
                description="y",
                embedding=candidate(PHOTOSYNTHESIS).embedding,
                embedding_model=MODEL,
            )
    with pytest.raises(DBAPIError, match="row-level security"):
        async with app_db.unit_of_work(ctx(seeded.ns_b)) as session:
            await REPO.insert_alias(
                session, seeded.ns_a, old_topic_id=uuid.uuid4(), canonical_topic_id=seeded.topic_id
            )

    assert len(await topic_rows(app_db, seeded.ns_a)) == 1


async def test_merge_topics_cannot_reach_another_namespaces_topics(
    app_db: Database, seeded: Seeded
) -> None:
    doc_b = await make_document(app_db, seeded.ns_b, "d1")
    topic_b = (await merge(app_db, doc_b, topics(candidate(RESPIRATION, (1,))))).topic_ids[0]
    before = await _state(app_db, seeded)

    with pytest.raises(TopicNotFound):
        async with app_db.unit_of_work(ctx(seeded.ns_b)) as session:
            await service().merge_topics(
                session, seeded.ns_b, source_topic_id=seeded.topic_id, target_topic_id=topic_b
            )

    assert await _state(app_db, seeded) == before


# --- delete ---------------------------------------------------------------------------


async def test_topic_repo_cannot_delete_another_namespaces_rows(
    app_db: Database, seeded: Seeded
) -> None:
    before = await _state(app_db, seeded)
    counts = []
    for context in _contexts(seeded):
        async with app_db.unit_of_work(ctx(context)) as session:
            counts.append(
                (
                    await REPO.delete_document_links(session, seeded.ns_b, seeded.doc.document_id),
                    await REPO.delete(session, seeded.ns_b, seeded.topic_id),
                )
            )

    assert counts == [(0, False)] * 2
    assert await _state(app_db, seeded) == before


async def test_detach_document_cannot_touch_another_namespaces_links(
    app_db: Database, seeded: Seeded
) -> None:
    before = await _state(app_db, seeded)

    async with app_db.unit_of_work(ctx(seeded.ns_b)) as session:
        detached = await service().detach_document(
            session,
            seeded.ns_b,
            collection_id=seeded.doc.collection_id,
            document_id=seeded.doc.document_id,
        )

    assert detached == 0
    assert await _state(app_db, seeded) == before
