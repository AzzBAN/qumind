"""Chunk read by ID against real Postgres, as the non-owner app role (plan P2B-02a, D35).

A chunk that is unknown, in another namespace, outside the allow-list, stale, or embedded with
another model is reported identically: it is only listed in ``missing``.
"""

import uuid
from dataclasses import dataclass
from typing import Any

import pytest
from sqlalchemy import event, text

from qumind.core.db.session import Database
from qumind.core.retrieval.repo import RetrievalRepo
from qumind.core.retrieval.schemas import ChunksByIds, RetrievalScope
from tests.integration.retrieval.rig import (
    DOCUMENTS,
    OTHER_MODEL,
    add_chunk_version,
    ctx,
    make_collection,
    make_document,
    scope_of,
    segment,
)
from tests.integration.retrieval.topic_rig import alias, make_topic
from tests.integration.seeding import owner_engine, seed_client_app, seed_namespace
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration

REPO = RetrievalRepo()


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


async def read(app_db: Database, scope: RetrievalScope, ids: list[uuid.UUID]) -> ChunksByIds:
    async with app_db.unit_of_work(ctx(scope.namespace_id)) as session:
        return await REPO.chunks_by_ids(session, scope, ids)


def found_ids(result: ChunksByIds) -> list[uuid.UUID]:
    return [served.chunk.chunk_id for served in result.chunks]


async def _reindex(app_db: Database, namespace_id: uuid.UUID, document_id: uuid.UUID) -> None:
    """Swap the served version from ``v1`` to ``v2``, leaving the v1 chunk rows behind."""
    async with app_db.unit_of_work(ctx(namespace_id)) as session:
        await session.execute(
            text("UPDATE document SET content_hash = 'v2' WHERE id = :id"), {"id": document_id}
        )
        assert await DOCUMENTS.mark_indexed(session, namespace_id, document_id, content_hash="v2")


# --- served version -----------------------------------------------------------------------


async def test_chunks_by_ids_returns_only_served_version(app_db: Database, world: World) -> None:
    col = await make_collection(app_db, world.ns_a, "col")
    doc = await make_document(app_db, world.ns_a, col, "d1", ["served v1"], content_hash="v1")
    async with app_db.unit_of_work(ctx(world.ns_a)) as session:
        document = await DOCUMENTS.get_by_id(session, world.ns_a, doc.document_id)
        assert document is not None
        v2 = await add_chunk_version(
            session, document, content_hash="v2", texts=["half-built v2"], model="fake-embedder-a"
        )
    scope = scope_of(world.ns_a, col)

    before = await read(app_db, scope, [*doc.chunk_ids, *v2])
    await _reindex(app_db, world.ns_a, doc.document_id)
    after = await read(app_db, scope, [*doc.chunk_ids, *v2])

    assert found_ids(before) == list(doc.chunk_ids)
    assert list(before.missing) == v2  # not yet swapped in
    assert found_ids(after) == v2
    assert list(after.missing) == list(doc.chunk_ids)  # stale after the re-index


async def test_chunks_by_ids_treats_another_embedding_model_as_missing(
    app_db: Database, world: World
) -> None:
    col = await make_collection(app_db, world.ns_a, "col")
    doc = await make_document(app_db, world.ns_a, col, "d1", ["old model"], model=OTHER_MODEL)

    result = await read(app_db, scope_of(world.ns_a, col), list(doc.chunk_ids))

    assert result.chunks == ()
    assert result.missing == doc.chunk_ids


# --- isolation and allow-list -------------------------------------------------------------


async def test_chunks_by_ids_rejects_other_namespace_chunk_as_missing(
    app_db: Database, world: World
) -> None:
    col_a = await make_collection(app_db, world.ns_a, "col")
    col_b = await make_collection(app_db, world.ns_b, "col")
    own = await make_document(app_db, world.ns_a, col_a, "d", ["own text"])
    foreign = await make_document(app_db, world.ns_b, col_b, "d", ["foreign text"])

    # The scope even lists B's collection: the namespace filter (and RLS) still hide it.
    result = await read(
        app_db, scope_of(world.ns_a, col_a, col_b), [*foreign.chunk_ids, *own.chunk_ids]
    )
    async with app_db.unit_of_work(ctx(world.ns_a)) as session:
        # The repo asked for B while the transaction is A's: RLS alone also yields nothing.
        cross = await REPO.chunks_by_ids(session, scope_of(world.ns_b, col_b), foreign.chunk_ids)

    assert found_ids(result) == list(own.chunk_ids)
    assert result.missing == foreign.chunk_ids
    assert cross.chunks == ()
    assert cross.missing == foreign.chunk_ids


async def test_chunks_by_ids_rejects_chunk_outside_allow_list(
    app_db: Database, world: World
) -> None:
    allowed = await make_collection(app_db, world.ns_a, "allowed")
    other = await make_collection(app_db, world.ns_a, "other")
    inside = await make_document(app_db, world.ns_a, allowed, "d1", ["inside"])
    outside = await make_document(app_db, world.ns_a, other, "d2", ["outside"])

    result = await read(
        app_db, scope_of(world.ns_a, allowed), [*outside.chunk_ids, *inside.chunk_ids]
    )

    assert found_ids(result) == list(inside.chunk_ids)
    assert result.missing == outside.chunk_ids


@pytest.mark.parametrize("case", ["unknown", "other_namespace", "outside", "stale", "unserved"])
async def test_chunks_by_ids_reports_every_unservable_chunk_identically(
    app_db: Database, world: World, case: str
) -> None:
    allowed = await make_collection(app_db, world.ns_a, "allowed")
    other = await make_collection(app_db, world.ns_a, "other")
    col_b = await make_collection(app_db, world.ns_b, "col")
    stale = await make_document(app_db, world.ns_a, allowed, "s", ["stale"], content_hash="v1")
    async with app_db.unit_of_work(ctx(world.ns_a)) as session:
        document = await DOCUMENTS.get_by_id(session, world.ns_a, stale.document_id)
        assert document is not None
        await add_chunk_version(
            session, document, content_hash="v2", texts=["fresh"], model="fake-embedder-a"
        )
    await _reindex(app_db, world.ns_a, stale.document_id)
    unserved = await make_document(app_db, world.ns_a, allowed, "u", ["queued"], indexed=False)
    ids = {
        "unknown": uuid.uuid4(),
        "other_namespace": (await make_document(app_db, world.ns_b, col_b, "f", ["x"])).chunk_ids[
            0
        ],
        "outside": (await make_document(app_db, world.ns_a, other, "o", ["y"])).chunk_ids[0],
        "stale": stale.chunk_ids[0],
        "unserved": unserved.chunk_ids[0],
    }

    result = await read(app_db, scope_of(world.ns_a, allowed), [ids[case]])

    assert result == ChunksByIds(chunks=(), missing=(ids[case],))


# --- order, content, topics ---------------------------------------------------------------


async def test_chunks_by_ids_keeps_requested_order(app_db: Database, world: World) -> None:
    first = await make_collection(app_db, world.ns_a, "first")
    second = await make_collection(app_db, world.ns_a, "second")
    d1 = await make_document(app_db, world.ns_a, first, "d1", ["a0", "a1", "a2"])
    d2 = await make_document(app_db, world.ns_a, second, "d2", ["b0", "b1"])
    ghost = uuid.uuid4()
    requested = [d2.chunk_ids[1], d1.chunk_ids[2], ghost, d1.chunk_ids[0], d2.chunk_ids[0]]

    result = await read(
        app_db, scope_of(world.ns_a, first, second), [*requested, d1.chunk_ids[2], ghost]
    )

    assert found_ids(result) == [i for i in requested if i != ghost]  # duplicates once
    assert result.missing == (ghost,)


async def test_chunks_by_ids_returns_chunk_fields_and_path(app_db: Database, world: World) -> None:
    col = await make_collection(app_db, world.ns_a, "col")
    path = [segment("unit-1", 0), segment("part-2", 1)]
    doc = await make_document(app_db, world.ns_a, col, "doc-1", ["alpha beta gamma"], path=path)

    result = await read(app_db, scope_of(world.ns_a, col), list(doc.chunk_ids))

    chunk = result.chunks[0].chunk
    assert (chunk.collection_id, chunk.document_id, chunk.document_key) == (
        col,
        doc.document_id,
        "doc-1",
    )
    assert (chunk.ordinal, chunk.text, chunk.token_count) == (0, "alpha beta gamma", 3)
    assert chunk.path_keys == ("unit-1", "part-2")


async def test_chunks_by_ids_returns_canonical_live_topic_ids(
    app_db: Database, world: World
) -> None:
    col = await make_collection(app_db, world.ns_a, "col")
    doc = await make_document(app_db, world.ns_a, col, "d", ["photo text", "unlinked text"])
    linked, plain = doc.chunk_ids
    heavy = await make_topic(app_db, world.ns_a, col, "heavy", {linked: 0.9})
    light = await make_topic(app_db, world.ns_a, col, "light", {linked: 0.2})
    orphan = await make_topic(app_db, world.ns_a, col, "orphan", {linked: 0.5})
    async with app_db.unit_of_work(ctx(world.ns_a)) as session:
        await session.execute(
            text("UPDATE topic SET document_count = 0 WHERE id = :id"), {"id": orphan}
        )
    await alias(app_db, world.ns_a, uuid.uuid4(), heavy)  # aliases never appear in links

    result = await read(app_db, scope_of(world.ns_a, col), [linked, plain])

    assert [served.topic_ids for served in result.chunks] == [(heavy, light), ()]


async def test_chunks_by_ids_with_no_ids_returns_empty_result(
    app_db: Database, world: World
) -> None:
    col = await make_collection(app_db, world.ns_a, "col")

    result = await read(app_db, scope_of(world.ns_a, col), [])

    assert result == ChunksByIds(chunks=(), missing=())


async def test_chunks_by_ids_runs_one_statement(app_db: Database, world: World) -> None:
    col = await make_collection(app_db, world.ns_a, "col")
    doc = await make_document(app_db, world.ns_a, col, "d", ["a", "b", "c"])
    await make_topic(app_db, world.ns_a, col, "t", {doc.chunk_ids[0]: 1.0})
    statements: list[str] = []

    def record(*args: Any) -> None:  # SQLAlchemy event signature
        statements.append(str(args[2]))

    event.listen(app_db.engine.sync_engine, "before_cursor_execute", record)
    try:
        async with app_db.unit_of_work(ctx(world.ns_a)) as session:
            statements.clear()  # drop the RLS context statements
            await REPO.chunks_by_ids(session, scope_of(world.ns_a, col), list(doc.chunk_ids))
    finally:
        event.remove(app_db.engine.sync_engine, "before_cursor_execute", record)

    assert len(statements) == 1
