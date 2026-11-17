"""full_scope retrieval against real Postgres, as the non-owner app role (plan P1-35)."""

import uuid
from dataclasses import dataclass

import pytest

from qumind.core.db.session import Database
from qumind.core.documents.errors import CollectionNotFound
from qumind.core.retrieval.budget import TokenBudget
from qumind.core.retrieval.errors import ScopeTooLarge
from qumind.core.retrieval.full_scope import FullScopeRetriever
from qumind.core.retrieval.schemas import RetrievalScope, RetrievedContext
from tests.integration.conftest import DbUrls
from tests.integration.retrieval.rig import (
    DOCUMENTS,
    MODEL,
    OTHER_MODEL,
    add_chunk_version,
    ctx,
    make_collection,
    make_document,
    scope_of,
    segment,
)
from tests.integration.seeding import owner_engine, seed_client_app, seed_namespace

pytestmark = pytest.mark.integration

BIG_BUDGET = TokenBudget(max_tokens=10_000)
RETRIEVER = FullScopeRetriever()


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


async def retrieve(
    app_db: Database, scope: RetrievalScope, budget: TokenBudget = BIG_BUDGET
) -> RetrievedContext:
    async with app_db.unit_of_work(ctx(scope.namespace_id)) as session:
        return await RETRIEVER.retrieve(session, scope, budget)


def texts_of(context: RetrievedContext) -> list[str]:
    return [chunk.text for chunk in context.chunks]


# --- allow-list -------------------------------------------------------------------------


async def test_full_scope_respects_allow_list(app_db: Database, world: World) -> None:
    allowed = await make_collection(app_db, world.ns_a, "allowed")
    other = await make_collection(app_db, world.ns_a, "other")
    await make_document(app_db, world.ns_a, allowed, "d1", ["in scope"])
    await make_document(app_db, world.ns_a, other, "d2", ["outside the allow-list"])

    context = await retrieve(app_db, scope_of(world.ns_a, allowed))

    assert texts_of(context) == ["in scope"]
    assert {c.collection_id for c in context.chunks} == {allowed}


async def test_full_scope_covers_every_listed_collection_in_list_order(
    app_db: Database, world: World
) -> None:
    first = await make_collection(app_db, world.ns_a, "first")
    second = await make_collection(app_db, world.ns_a, "second")
    await make_document(app_db, world.ns_a, first, "d1", ["from first"])
    await make_document(app_db, world.ns_a, second, "d2", ["from second"])

    context = await retrieve(app_db, scope_of(world.ns_a, second, first))

    assert texts_of(context) == ["from second", "from first"]


async def test_unknown_collection_in_allow_list_is_not_found(
    app_db: Database, world: World
) -> None:
    known = await make_collection(app_db, world.ns_a, "known")

    with pytest.raises(CollectionNotFound):
        await retrieve(app_db, scope_of(world.ns_a, known, uuid.uuid4()))


# --- ordering ---------------------------------------------------------------------------


async def test_full_scope_orders_by_path_then_ordinal(app_db: Database, world: World) -> None:
    col = await make_collection(app_db, world.ns_a, "col")
    # Created in reverse of reading order; sort_order (not key or creation) decides the order.
    await make_document(
        app_db, world.ns_a, col, "late", ["late-0", "late-1"],
        path=[segment("zeta", 2)],
    )  # fmt: skip
    await make_document(
        app_db, world.ns_a, col, "early-b", ["early-b-0"],
        path=[segment("alpha", 1), segment("sec-b", 2)],
    )  # fmt: skip
    await make_document(
        app_db, world.ns_a, col, "early-a", ["early-a-0", "early-a-1", "early-a-2"],
        path=[segment("alpha", 1), segment("sec-a", 1)],
    )  # fmt: skip

    context = await retrieve(app_db, scope_of(world.ns_a, col))

    assert texts_of(context) == [
        "early-a-0",
        "early-a-1",
        "early-a-2",
        "early-b-0",
        "late-0",
        "late-1",
    ]


async def test_full_scope_ties_on_path_break_by_document_key(
    app_db: Database, world: World
) -> None:
    col = await make_collection(app_db, world.ns_a, "col")
    await make_document(app_db, world.ns_a, col, "doc-b", ["b"], path=[segment("u", 1)])
    await make_document(app_db, world.ns_a, col, "doc-a", ["a"], path=[segment("u", 1)])

    context = await retrieve(app_db, scope_of(world.ns_a, col))

    assert texts_of(context) == ["a", "b"]


# --- budget -----------------------------------------------------------------------------


async def test_full_scope_signals_scope_too_large(app_db: Database, world: World) -> None:
    col = await make_collection(app_db, world.ns_a, "col")
    await make_document(app_db, world.ns_a, col, "d1", ["a", "b", "c"], token_count=40)

    with pytest.raises(ScopeTooLarge) as caught:
        await retrieve(app_db, scope_of(world.ns_a, col), TokenBudget(max_tokens=100))

    assert caught.value.data == {"total_tokens": 120, "budget_tokens": 100}


async def test_full_scope_accepts_scope_exactly_at_budget(app_db: Database, world: World) -> None:
    col = await make_collection(app_db, world.ns_a, "col")
    await make_document(app_db, world.ns_a, col, "d1", ["a", "b"], token_count=50)

    context = await retrieve(app_db, scope_of(world.ns_a, col), TokenBudget(max_tokens=100))

    assert context.metadata.token_count == 100
    assert context.metadata.chunk_count == 2
    assert context.metadata.strategy == "full_scope"


async def test_full_scope_of_empty_collection_returns_no_chunks(
    app_db: Database, world: World
) -> None:
    col = await make_collection(app_db, world.ns_a, "col")

    context = await retrieve(app_db, scope_of(world.ns_a, col))

    assert context.chunks == ()
    assert context.metadata.token_count == 0


# --- path prefix ------------------------------------------------------------------------


async def test_path_prefix_filters_every_listed_collection(app_db: Database, world: World) -> None:
    first = await make_collection(app_db, world.ns_a, "first")
    second = await make_collection(app_db, world.ns_a, "second")
    for col, tag in ((first, "first"), (second, "second")):
        await make_document(
            app_db, world.ns_a, col, "in", [f"{tag} in"], path=[segment("ch-1", 1), segment("s", 1)]
        )
        await make_document(
            app_db, world.ns_a, col, "out", [f"{tag} out"], path=[segment("ch-2", 2)]
        )
        await make_document(app_db, world.ns_a, col, "root", [f"{tag} root"], path=[])

    context = await retrieve(app_db, scope_of(world.ns_a, first, second, path_prefix=("ch-1",)))

    assert texts_of(context) == ["first in", "second in"]


async def test_path_prefix_matches_segment_by_position_not_anywhere(
    app_db: Database, world: World
) -> None:
    col = await make_collection(app_db, world.ns_a, "col")
    await make_document(
        app_db, world.ns_a, col, "d1", ["nested"], path=[segment("ch-2", 1), segment("ch-1", 1)]
    )

    context = await retrieve(app_db, scope_of(world.ns_a, col, path_prefix=("ch-1",)))

    assert context.chunks == ()


async def test_multi_segment_path_prefix_requires_every_segment(
    app_db: Database, world: World
) -> None:
    col = await make_collection(app_db, world.ns_a, "col")
    await make_document(
        app_db, world.ns_a, col, "hit", ["hit"], path=[segment("a", 1), segment("b", 1)]
    )
    await make_document(
        app_db, world.ns_a, col, "miss", ["miss"], path=[segment("a", 1), segment("c", 1)]
    )
    await make_document(app_db, world.ns_a, col, "short", ["short"], path=[segment("a", 1)])

    context = await retrieve(app_db, scope_of(world.ns_a, col, path_prefix=("a", "b")))

    assert texts_of(context) == ["hit"]


# --- served version and model -----------------------------------------------------------


async def test_only_indexed_version_chunks_returned(app_db: Database, world: World) -> None:
    col = await make_collection(app_db, world.ns_a, "col")
    doc = await make_document(app_db, world.ns_a, col, "d1", ["served v1"], content_hash="v1")
    async with app_db.unit_of_work(ctx(world.ns_a)) as session:
        # A newer, not-yet-swapped version coexists with the served one (B17).
        document = await DOCUMENTS.get_by_id(session, world.ns_a, doc.document_id)
        assert document is not None
        await add_chunk_version(
            session, document, content_hash="v2", texts=["half-built v2"], model=MODEL
        )
    await make_document(app_db, world.ns_a, col, "d2", ["never indexed"], indexed=False)

    context = await retrieve(app_db, scope_of(world.ns_a, col))

    assert texts_of(context) == ["served v1"]


async def test_only_active_embedding_model_chunks_returned(app_db: Database, world: World) -> None:
    col = await make_collection(app_db, world.ns_a, "col")
    await make_document(app_db, world.ns_a, col, "d1", ["active"], model=MODEL)
    await make_document(app_db, world.ns_a, col, "d2", ["stale model"], model=OTHER_MODEL)

    active = await retrieve(app_db, scope_of(world.ns_a, col, model=MODEL))
    other = await retrieve(app_db, scope_of(world.ns_a, col, model=OTHER_MODEL))

    assert texts_of(active) == ["active"]
    assert texts_of(other) == ["stale model"]


async def test_budget_counts_only_served_active_model_chunks(
    app_db: Database, world: World
) -> None:
    col = await make_collection(app_db, world.ns_a, "col")
    await make_document(app_db, world.ns_a, col, "d1", ["fits"], token_count=60)
    await make_document(
        app_db, world.ns_a, col, "d2", ["other model"], model=OTHER_MODEL, token_count=500
    )
    await make_document(app_db, world.ns_a, col, "d3", ["unserved"], indexed=False, token_count=500)

    context = await retrieve(app_db, scope_of(world.ns_a, col), TokenBudget(max_tokens=100))

    assert texts_of(context) == ["fits"]


# --- isolation --------------------------------------------------------------------------


async def test_namespace_a_cannot_retrieve_namespace_b_chunks(
    app_db: Database, world: World
) -> None:
    col_a = await make_collection(app_db, world.ns_a, "col")
    col_b = await make_collection(app_db, world.ns_b, "col")
    await make_document(app_db, world.ns_a, col_a, "d1", ["a's content"])
    await make_document(app_db, world.ns_b, col_b, "d1", ["b's secret"])

    own = await retrieve(app_db, scope_of(world.ns_a, col_a))
    # B's collection id handed to A's scope must look exactly like an unknown collection.
    with pytest.raises(CollectionNotFound):
        await retrieve(app_db, scope_of(world.ns_a, col_b))

    assert texts_of(own) == ["a's content"]


async def test_scope_naming_other_namespace_collection_under_its_own_context_is_not_found(
    app_db: Database, world: World
) -> None:
    col_a = await make_collection(app_db, world.ns_a, "col")
    await make_document(app_db, world.ns_a, col_a, "d1", ["a's content"])

    # B's RLS context with A's collection in scope: nothing is visible and nothing leaks.
    async with app_db.unit_of_work(ctx(world.ns_b)) as session:
        with pytest.raises(CollectionNotFound):
            await RETRIEVER.retrieve(session, scope_of(world.ns_b, col_a), BIG_BUDGET)


async def test_rls_blocks_cross_namespace_rows_even_with_mismatched_scope(
    app_db: Database, world: World
) -> None:
    col_a = await make_collection(app_db, world.ns_a, "col")
    await make_document(app_db, world.ns_a, col_a, "d1", ["a's content"])

    # The scope names A, but the transaction runs under B's RLS context: fail closed.
    async with app_db.unit_of_work(ctx(world.ns_b)) as session:
        with pytest.raises(CollectionNotFound):
            await RETRIEVER.retrieve(session, scope_of(world.ns_a, col_a), BIG_BUDGET)
