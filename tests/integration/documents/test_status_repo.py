"""Collection status aggregates: served chunks, failed-document listing, namespace isolation
(plan P1-34)."""

import uuid
from dataclasses import dataclass

import pytest

from qumind.core.db.session import Database
from qumind.core.documents.repo import DocumentRepo
from qumind.core.documents.schemas import NewChunk
from qumind.core.documents.status_repo import CollectionStatusRepo
from qumind.core.topics.listing import TopicListRepo
from tests.integration.conftest import DbUrls
from tests.integration.seeding import owner_engine, seed_client_app, seed_namespace
from tests.integration.topics.rig import (
    CHUNKS,
    EMBEDDER,
    MODEL,
    OTHER_MODEL,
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

STATUS = CollectionStatusRepo()
DOCUMENTS = DocumentRepo()
TOPICS = TopicListRepo()
ERROR = {"code": "empty_file", "message": "The file has no text", "data": {"secret": "x"}}


@dataclass(frozen=True, slots=True)
class Seeded:
    ns_a: uuid.UUID
    ns_b: uuid.UUID


@pytest.fixture
async def seeded(migrated_db: DbUrls) -> Seeded:
    async with owner_engine(migrated_db) as eng:
        app = await seed_client_app(eng, "a")
        return Seeded(await seed_namespace(eng, app, "a"), await seed_namespace(eng, app, "b"))


async def _index(app_db: Database, doc: Doc) -> None:
    async with app_db.unit_of_work(ctx(doc.namespace_id)) as s:
        assert await DOCUMENTS.mark_indexed(s, doc.namespace_id, doc.document_id, content_hash="h1")


async def _fail(app_db: Database, doc: Doc, error: dict[str, object] | None = ERROR) -> None:
    async with app_db.unit_of_work(ctx(doc.namespace_id)) as s:
        assert await DOCUMENTS.mark_failed(
            s, doc.namespace_id, doc.document_id, content_hash="h1", index_error=error or {}
        )


async def test_served_stats_count_only_served_chunks(app_db: Database, seeded: Seeded) -> None:
    served = await make_document(app_db, seeded.ns_a, "served")
    await make_document(app_db, seeded.ns_a, "unindexed", model=OTHER_MODEL)
    await _index(app_db, served)

    async with app_db.unit_of_work(ctx(seeded.ns_a)) as s:
        stats = await STATUS.served_chunk_stats(s, seeded.ns_a, served.collection_id)

    assert stats.chunk_count == 3
    assert stats.embedding_model == MODEL
    assert stats.last_indexed_at is not None


async def test_served_stats_ignore_newer_unserved_version_of_same_document(
    app_db: Database, seeded: Seeded
) -> None:
    doc = await make_document(app_db, seeded.ns_a, "d")
    await _index(app_db, doc)  # serves h1 chunks (MODEL)
    async with app_db.unit_of_work(ctx(seeded.ns_a)) as s:
        await CHUNKS.insert_version(
            s,
            seeded.ns_a,
            collection_id=doc.collection_id,
            document_id=doc.document_id,
            content_hash="h2",  # newer, built with another model, never marked indexed
            embedding_model=OTHER_MODEL,
            chunks=[
                NewChunk(
                    ordinal=0,
                    text="newer",
                    token_count=1,
                    heading_trail=(),
                    document_path=(),
                    page_start=None,
                    page_end=None,
                    embedding=tuple(EMBEDDER.embed("newer")),
                )
            ],
        )

    async with app_db.unit_of_work(ctx(seeded.ns_a)) as s:
        stats = await STATUS.served_chunk_stats(s, seeded.ns_a, doc.collection_id)

    assert (stats.chunk_count, stats.embedding_model) == (3, MODEL)


async def test_served_stats_of_collection_with_nothing_served_are_empty(
    app_db: Database, seeded: Seeded
) -> None:
    doc = await make_document(app_db, seeded.ns_a, "d")

    async with app_db.unit_of_work(ctx(seeded.ns_a)) as s:
        stats = await STATUS.served_chunk_stats(s, seeded.ns_a, doc.collection_id)

    assert (stats.chunk_count, stats.embedding_model, stats.last_indexed_at) == (0, None, None)


async def test_list_failed_returns_code_and_message_only_ordered_and_capped(
    app_db: Database, seeded: Seeded
) -> None:
    docs = [await make_document(app_db, seeded.ns_a, f"d{i}") for i in range(3)]
    for doc in docs:
        await _fail(app_db, doc)
    await make_document(app_db, seeded.ns_a, "fine")

    async with app_db.unit_of_work(ctx(seeded.ns_a)) as s:
        failed = await STATUS.list_failed(s, seeded.ns_a, docs[0].collection_id, limit=2)

    assert [(f.document_key, f.code, f.message) for f in failed] == [
        ("d0", "empty_file", "The file has no text"),
        ("d1", "empty_file", "The file has no text"),
    ]


async def test_list_failed_falls_back_when_index_error_is_missing(
    app_db: Database, seeded: Seeded
) -> None:
    doc = await make_document(app_db, seeded.ns_a, "d")
    await _fail(app_db, doc, error=None)

    async with app_db.unit_of_work(ctx(seeded.ns_a)) as s:
        failed = await STATUS.list_failed(s, seeded.ns_a, doc.collection_id, limit=5)

    assert [(f.code, f.message) for f in failed] == [("unknown", "Indexing failed")]


async def test_count_visible_topics_skips_orphans(app_db: Database, seeded: Seeded) -> None:
    doc = await make_document(app_db, seeded.ns_a, "d")
    await merge(app_db, doc, topics(candidate(PHOTOSYNTHESIS), candidate(RESPIRATION, (1,))))
    await merge(app_db, doc, topics(candidate(PHOTOSYNTHESIS)))

    async with app_db.unit_of_work(ctx(seeded.ns_a)) as s:
        count = await TOPICS.count_visible(s, seeded.ns_a, doc.collection_id)

    assert count == 1


async def test_namespace_b_cannot_see_namespace_a_status_aggregates(
    app_db: Database, seeded: Seeded
) -> None:
    doc = await make_document(app_db, seeded.ns_a, "d")
    await _index(app_db, doc)
    await merge(app_db, doc, topics(candidate(PHOTOSYNTHESIS)))
    await _fail(app_db, await make_document(app_db, seeded.ns_a, "bad"))

    async with app_db.unit_of_work(ctx(seeded.ns_b)) as s:
        stats = await STATUS.served_chunk_stats(s, seeded.ns_b, doc.collection_id)
        failed = await STATUS.list_failed(s, seeded.ns_b, doc.collection_id, limit=10)
        topic_count = await TOPICS.count_visible(s, seeded.ns_b, doc.collection_id)
    async with app_db.unit_of_work(ctx(seeded.ns_a)) as s:
        # Even with the wrong ids under A's own context, B's id returns nothing.
        crossed = await STATUS.served_chunk_stats(s, seeded.ns_b, doc.collection_id)

    assert (stats.chunk_count, failed, topic_count, crossed.chunk_count) == (0, [], 0, 0)
