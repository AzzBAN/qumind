"""The chunk read port as a pipeline sees it, built by ``PipelineContextFactory`` (P2B-02a).

Runs as the non-owner app role, so RLS applies under the namespace filter.
"""

import uuid
from dataclasses import dataclass
from typing import cast

import pytest

from qumind.core.config import TopicSettings
from qumind.core.db.session import Database
from qumind.core.jobs.context import PipelineContextFactory, RecorderSource
from qumind.core.llm.gateway import ModelGateway
from qumind.core.retrieval.targeted import TargetedRetriever
from qumind.core.topics.service import TopicService
from tests.integration.retrieval.rig import MODEL, make_collection, make_document
from tests.integration.retrieval.topic_rig import make_topic
from tests.integration.seeding import owner_engine, seed_client_app, seed_namespace
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration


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


class NoRecorders:
    def recorder_for(self, source: object) -> object:
        return object()


def _factory(app_db: Database) -> PipelineContextFactory:
    return PipelineContextFactory(
        db=app_db,
        gateway=cast("ModelGateway", object()),  # never called: a chunk read makes no model call
        recorders=cast("RecorderSource", NoRecorders()),
        targeted=TargetedRetriever(TopicService(TopicSettings())),
        embedding_model=MODEL,
    )


async def test_prevalidate_context_reads_own_chunks_with_topics_and_hides_foreign_ones(
    app_db: Database, world: World
) -> None:
    col_a = await make_collection(app_db, world.ns_a, "c")
    col_b = await make_collection(app_db, world.ns_b, "c")
    own = await make_document(app_db, world.ns_a, col_a, "d", ["own text"])
    foreign = await make_document(app_db, world.ns_b, col_b, "d", ["foreign text"])
    topic = await make_topic(app_db, world.ns_a, col_a, "t", {own.chunk_ids[0]: 1.0})
    ctx = _factory(app_db).for_prevalidate(world.ns_a)

    result = await ctx.chunks.by_ids(ctx.scope([col_a]), [foreign.chunk_ids[0], own.chunk_ids[0]])

    assert [served.chunk.chunk_id for served in result.chunks] == [own.chunk_ids[0]]
    assert result.chunks[0].topic_ids == (topic,)
    assert result.missing == (foreign.chunk_ids[0],)


async def test_attempt_context_chunk_read_is_scoped_to_the_active_embedding_model(
    app_db: Database, world: World
) -> None:
    col = await make_collection(app_db, world.ns_a, "c")
    old = await make_document(app_db, world.ns_a, col, "d", ["old"], model="other-model")
    ctx = _factory(app_db).for_attempt(world.ns_a, uuid.uuid4(), 1)

    result = await ctx.chunks.by_ids(ctx.scope([col]), list(old.chunk_ids))

    assert result.chunks == ()
    assert result.missing == old.chunk_ids
