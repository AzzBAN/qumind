"""Topic listing and document status counts: ordering, visibility, and namespace isolation
(plan P1-34, isolation rules: read)."""

import uuid
from dataclasses import dataclass

import pytest

from qumind.core.db.session import Database
from qumind.core.documents.models import DocumentStatus
from qumind.core.documents.repo import DocumentRepo
from qumind.core.topics.listing import InvalidCursor, TopicLister, TopicListRepo
from tests.integration.conftest import DbUrls
from tests.integration.seeding import owner_engine, seed_client_app, seed_namespace
from tests.integration.topics.rig import (
    DIGESTION,
    PHOTOSYNTHESIS,
    RESPIRATION,
    Doc,
    candidate,
    ctx,
    make_document,
    merge,
    topics,
)

pytestmark = pytest.mark.integration

REPO = TopicListRepo()
LISTER = TopicLister()
DOCUMENTS = DocumentRepo()


@dataclass(frozen=True, slots=True)
class Seeded:
    ns_a: uuid.UUID
    ns_b: uuid.UUID
    doc: Doc  # in namespace A, linked to three topics


@pytest.fixture
async def seeded(migrated_db: DbUrls, app_db: Database) -> Seeded:
    async with owner_engine(migrated_db) as eng:
        app = await seed_client_app(eng, "a")
        ns_a = await seed_namespace(eng, app, "a")
        ns_b = await seed_namespace(eng, app, "b")
    doc = await make_document(app_db, ns_a, "d1")
    await merge(
        app_db,
        doc,
        topics(candidate(PHOTOSYNTHESIS), candidate(RESPIRATION, (1,)), candidate(DIGESTION, (2,))),
    )
    return Seeded(ns_a, ns_b, doc)


async def test_list_visible_returns_collection_topics_oldest_first(
    app_db: Database, seeded: Seeded
) -> None:
    async with app_db.unit_of_work(ctx(seeded.ns_a)) as s:
        rows = await REPO.list_visible(
            s, seeded.ns_a, seeded.doc.collection_id, after=None, limit=10
        )

    expected = {PHOTOSYNTHESIS[0], RESPIRATION[0], DIGESTION[0]}
    assert {r.label for r in rows} == expected
    assert [(r.created_at, r.id) for r in rows] == sorted((r.created_at, r.id) for r in rows)
    assert all(r.document_count == 1 for r in rows)


async def test_list_visible_hides_orphaned_topics(app_db: Database, seeded: Seeded) -> None:
    other = await make_document(app_db, seeded.ns_a, "d2")
    await merge(app_db, other, topics(candidate(PHOTOSYNTHESIS), candidate(RESPIRATION, (1,))))
    # Re-merging d1 without Digestion leaves that topic with no document.
    await merge(app_db, seeded.doc, topics(candidate(PHOTOSYNTHESIS), candidate(RESPIRATION)))
    async with app_db.unit_of_work(ctx(seeded.ns_a)) as s:
        rows = await REPO.list_visible(
            s, seeded.ns_a, seeded.doc.collection_id, after=None, limit=10
        )

    assert DIGESTION[0] not in [r.label for r in rows]
    assert [r.document_count for r in rows] == [2, 2]


async def test_lister_pages_without_gaps_or_repeats(app_db: Database, seeded: Seeded) -> None:
    async with app_db.unit_of_work(ctx(seeded.ns_a)) as s:
        first = await LISTER.list_topics(s, seeded.ns_a, seeded.doc.collection_id, limit=2)
        assert first.next_cursor is not None
        second = await LISTER.list_topics(
            s, seeded.ns_a, seeded.doc.collection_id, cursor=first.next_cursor, limit=2
        )

    labels = [t.label for t in (*first.items, *second.items)]
    assert len(labels) == 3
    assert set(labels) == {PHOTOSYNTHESIS[0], RESPIRATION[0], DIGESTION[0]}
    assert second.next_cursor is None


async def test_lister_rejects_forged_cursor(app_db: Database, seeded: Seeded) -> None:
    async with app_db.unit_of_work(ctx(seeded.ns_a)) as s:
        with pytest.raises(InvalidCursor):
            await LISTER.list_topics(s, seeded.ns_a, seeded.doc.collection_id, cursor="zzz")


@pytest.mark.parametrize("limit", [0, 101])
async def test_lister_rejects_limit_out_of_range(
    app_db: Database, seeded: Seeded, limit: int
) -> None:
    async with app_db.unit_of_work(ctx(seeded.ns_a)) as s:
        with pytest.raises(ValueError, match="limit"):
            await LISTER.list_topics(s, seeded.ns_a, seeded.doc.collection_id, limit=limit)


async def test_namespace_b_cannot_list_namespace_a_topics_under_its_own_context(
    app_db: Database, seeded: Seeded
) -> None:
    async with app_db.unit_of_work(ctx(seeded.ns_b)) as s:
        rows = await REPO.list_visible(
            s, seeded.ns_b, seeded.doc.collection_id, after=None, limit=10
        )

    assert rows == []


async def test_namespace_b_id_cannot_list_namespace_a_topics_under_a_context(
    app_db: Database, seeded: Seeded
) -> None:
    async with app_db.unit_of_work(ctx(seeded.ns_a)) as s:
        rows = await REPO.list_visible(
            s, seeded.ns_b, seeded.doc.collection_id, after=None, limit=10
        )

    assert rows == []


async def test_count_by_status_counts_own_collection_only(app_db: Database, seeded: Seeded) -> None:
    async with app_db.unit_of_work(ctx(seeded.ns_a)) as s:
        own = await DOCUMENTS.count_by_status(s, seeded.ns_a, seeded.doc.collection_id)
        cross = await DOCUMENTS.count_by_status(s, seeded.ns_b, seeded.doc.collection_id)

    assert own == {DocumentStatus.PENDING: 1}
    assert cross == {}
