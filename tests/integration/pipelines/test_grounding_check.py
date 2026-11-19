"""``grounding_check`` against real Postgres as the non-owner app role (plan P2B-04).

Submission (``prevalidate``) and run go through the real ``PipelineContextFactory`` ports, so
the namespace filter, the collection allow-list, the served version and RLS all apply. A chunk
that is unknown, in another namespace, outside the allow-list, or stale must be rejected
identically: the client can never tell the cases apart.
"""

import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, cast

import httpx
import pytest
from sqlalchemy import text

from qumind.core.config import ModelRole, TopicSettings
from qumind.core.db.session import Database
from qumind.core.errors import InvalidInputError
from qumind.core.jobs.context import PipelineContextFactory, RecorderSource
from qumind.core.jobs.errors import ChunksUnavailable
from qumind.core.retrieval.targeted import TargetedRetriever
from qumind.core.topics.service import TopicService
from qumind.pipelines.grounding_check.pipeline import REGISTRATION
from qumind.pipelines.grounding_check.schemas import GroundingCheckInput
from tests.fakes.model_server import FakeModelServer
from tests.fakes.verifier import VerifierResponder
from tests.integration.retrieval.rig import (
    DOCUMENTS,
    MODEL,
    add_chunk_version,
    ctx,
    make_collection,
    make_document,
)
from tests.integration.seeding import owner_engine, seed_client_app, seed_namespace
from tests.support.postgres import DbUrls
from tests.unit.core.llm.conftest import RecordingRecorder, make_gateway, role

pytestmark = pytest.mark.integration

VERIFIER_MODEL = "fake-verifier"
FACT = "Water boils at 100 degrees Celsius at sea level."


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


@dataclass
class Recorders:
    recorder: RecordingRecorder

    def recorder_for(self, source: object) -> RecordingRecorder:
        return self.recorder


@pytest.fixture
def server() -> FakeModelServer:
    return FakeModelServer(chat_models={VERIFIER_MODEL: VerifierResponder()})


@pytest.fixture
async def client(server: FakeModelServer) -> AsyncIterator[httpx.AsyncClient]:
    async with server.client(timeout=None) as c:
        yield c


@pytest.fixture
def recorder() -> RecordingRecorder:
    return RecordingRecorder()


@pytest.fixture
def factory(
    app_db: Database, client: httpx.AsyncClient, recorder: RecordingRecorder
) -> PipelineContextFactory:
    return PipelineContextFactory(
        db=app_db,
        gateway=make_gateway(client, {ModelRole.VERIFIER: role(VERIFIER_MODEL)}),
        recorders=cast("RecorderSource", Recorders(recorder)),
        targeted=TargetedRetriever(TopicService(TopicSettings())),
        embedding_model=MODEL,
    )


def check_input(*chunk_ids: uuid.UUID, claim: str = FACT) -> GroundingCheckInput:
    raw: dict[str, Any] = {
        "collection_keys": ["allowed"],
        "items": [{"item_key": "i1", "claim": claim, "chunk_ids": [str(i) for i in chunk_ids]}],
    }
    return GroundingCheckInput.model_validate(raw)


async def reindex(app_db: Database, namespace_id: uuid.UUID, document_id: uuid.UUID) -> None:
    """Serve a new version ``v2`` of the document; its ``v1`` chunk IDs become stale."""
    async with app_db.unit_of_work(ctx(namespace_id)) as session:
        document = await DOCUMENTS.get_by_id(session, namespace_id, document_id)
        assert document is not None
        await add_chunk_version(session, document, content_hash="v2", texts=["new"], model=MODEL)
        await session.execute(
            text("UPDATE document SET content_hash = 'v2' WHERE id = :id"), {"id": document_id}
        )
        assert await DOCUMENTS.mark_indexed(session, namespace_id, document_id, content_hash="v2")


@pytest.mark.parametrize("case", ["unknown", "other_namespace", "outside_allow_list", "stale"])
async def test_prevalidate_chunk_in_other_namespace_looks_missing(
    app_db: Database, world: World, factory: PipelineContextFactory, case: str
) -> None:
    allowed = await make_collection(app_db, world.ns_a, "allowed")
    other = await make_collection(app_db, world.ns_a, "other")
    foreign_col = await make_collection(app_db, world.ns_b, "allowed")  # same key, namespace B
    own = await make_document(app_db, world.ns_a, allowed, "own", [FACT])
    stale = await make_document(app_db, world.ns_a, allowed, "s", ["old"], content_hash="v1")
    await reindex(app_db, world.ns_a, stale.document_id)
    candidates = {
        "unknown": uuid.uuid4(),
        "other_namespace": (
            await make_document(app_db, world.ns_b, foreign_col, "f", [FACT])
        ).chunk_ids[0],
        "outside_allow_list": (
            await make_document(app_db, world.ns_a, other, "o", [FACT])
        ).chunk_ids[0],
        "stale": stale.chunk_ids[0],
    }
    rejected = candidates[case]
    assert REGISTRATION.prevalidate is not None

    with pytest.raises(InvalidInputError) as raised:
        await REGISTRATION.prevalidate(
            factory.for_prevalidate(world.ns_a), check_input(own.chunk_ids[0], rejected)
        )

    assert raised.value.code == "invalid_job_input"
    assert raised.value.data == {"reason": "chunk_not_found", "chunk_ids": [str(rejected)]}


async def test_prevalidate_accepts_own_served_chunks(
    app_db: Database, world: World, factory: PipelineContextFactory, server: FakeModelServer
) -> None:
    allowed = await make_collection(app_db, world.ns_a, "allowed")
    own = await make_document(app_db, world.ns_a, allowed, "own", [FACT, "More text."])
    assert REGISTRATION.prevalidate is not None

    await REGISTRATION.prevalidate(factory.for_prevalidate(world.ns_a), check_input(*own.chunk_ids))

    assert server.requests == ()


async def test_run_against_database_returns_verdicts_and_meters_the_verifier(
    app_db: Database,
    world: World,
    factory: PipelineContextFactory,
    recorder: RecordingRecorder,
) -> None:
    allowed = await make_collection(app_db, world.ns_a, "allowed")
    own = await make_document(app_db, world.ns_a, allowed, "own", [FACT, "Unrelated words."])

    output = await REGISTRATION.run(
        factory.for_attempt(world.ns_a, uuid.uuid4(), 1), check_input(*own.chunk_ids)
    )

    [result] = output.items
    assert (result.item_key, result.verdict) == ("i1", "supported")
    assert result.relied_on_chunk_ids == (own.chunk_ids[0],)
    assert output.prompt_version == "grounding_check.v1"
    assert [e.role for e in recorder.events] == [ModelRole.VERIFIER]


async def test_chunk_reindexed_after_submission_fails_run_with_chunks_unavailable(
    app_db: Database, world: World, factory: PipelineContextFactory, server: FakeModelServer
) -> None:
    allowed = await make_collection(app_db, world.ns_a, "allowed")
    doc = await make_document(app_db, world.ns_a, allowed, "d", [FACT], content_hash="v1")
    job_input = check_input(*doc.chunk_ids)
    assert REGISTRATION.prevalidate is not None
    await REGISTRATION.prevalidate(factory.for_prevalidate(world.ns_a), job_input)
    await reindex(app_db, world.ns_a, doc.document_id)

    with pytest.raises(ChunksUnavailable) as raised:
        await REGISTRATION.run(factory.for_attempt(world.ns_a, uuid.uuid4(), 1), job_input)

    assert raised.value.data == {"chunk_ids": [str(doc.chunk_ids[0])]}
    assert server.requests == ()
