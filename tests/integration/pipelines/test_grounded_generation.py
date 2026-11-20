"""``grounded_generation`` submission against real Postgres as the non-owner app role (P2B-05).

``prevalidate`` goes through the real ``PipelineContextFactory`` ports, so the namespace
filter, the collection allow-list, the served version and RLS all apply. A chunk that is
unknown, in another namespace, outside the allow-list, or stale must be rejected identically:
the client can never tell the cases apart. ``run`` (P2B-06) is exercised end to end against
the same ports: provenance comes from the database, and a chunk re-indexed after submission
fails the job before any model call.
"""

import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, cast

import httpx
import pytest

from qumind.core.config import ModelRole, TopicSettings
from qumind.core.db.session import Database
from qumind.core.errors import QumindError
from qumind.core.jobs.context import PipelineContextFactory, RecorderSource
from qumind.core.jobs.errors import ChunksUnavailable
from qumind.core.retrieval.targeted import TargetedRetriever
from qumind.core.topics.service import TopicService
from qumind.pipelines.grounded_generation.config import GroundedGenerationSettings
from qumind.pipelines.grounded_generation.pipeline import REGISTRATION, build_registration
from qumind.pipelines.grounded_generation.schemas import GroundedGenerationInput
from tests.fakes.generator import GeneratorResponder
from tests.fakes.model_server import FakeModelServer
from tests.fakes.verifier import VerifierResponder
from tests.integration.pipelines.test_grounding_check import reindex
from tests.integration.retrieval.rig import MODEL, make_collection, make_document
from tests.integration.retrieval.topic_rig import make_topic
from tests.integration.seeding import owner_engine, seed_client_app, seed_namespace
from tests.support.postgres import DbUrls
from tests.unit.core.llm.conftest import RecordingRecorder, make_gateway, role

pytestmark = pytest.mark.integration

GENERATOR_MODEL = "fake-generator"
VERIFIER_MODEL = "fake-verifier"
FACT = "Water boils at 100 degrees Celsius at sea level."
UNRELATED = "The Pacific is the largest ocean on Earth."
DENIAL = "Water does not boil at 100 degrees Celsius at sea level."
FAKTA = "Air mendidih pada suhu 100 derajat Celsius di permukaan laut."
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"statement": {"type": "string", "maxLength": 300}},
    "required": ["statement"],
}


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
    return FakeModelServer(
        chat_models={GENERATOR_MODEL: GeneratorResponder(), VERIFIER_MODEL: VerifierResponder()}
    )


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
        gateway=make_gateway(
            client,
            {ModelRole.GENERATOR: role(GENERATOR_MODEL), ModelRole.VERIFIER: role(VERIFIER_MODEL)},
        ),
        recorders=cast("RecorderSource", Recorders(recorder)),
        targeted=TargetedRetriever(TopicService(TopicSettings())),
        embedding_model=MODEL,
    )


def gen_input(*tasks: tuple[str, tuple[uuid.UUID, ...]], count: int = 2) -> GroundedGenerationInput:
    raw: dict[str, Any] = {
        "collection_keys": ["allowed"],
        "schema": SCHEMA,
        "tasks": [
            {
                "task_key": key,
                "instruction": "Write one short statement that the sources support.",
                "chunk_ids": [str(i) for i in ids],
                "count": count,
            }
            for key, ids in tasks
        ],
    }
    return GroundedGenerationInput.model_validate(raw)


async def test_prevalidate_unknown_other_namespace_and_stale_chunks_look_identical(
    app_db: Database, world: World, factory: PipelineContextFactory, server: FakeModelServer
) -> None:
    # Arrange: one served chunk of our own, and one rejected candidate per case.
    allowed = await make_collection(app_db, world.ns_a, "allowed")
    other = await make_collection(app_db, world.ns_a, "other")
    foreign_col = await make_collection(app_db, world.ns_b, "allowed")  # same key, namespace B
    own = await make_document(app_db, world.ns_a, allowed, "own", [FACT])
    stale = await make_document(app_db, world.ns_a, allowed, "s", ["old"], content_hash="v1")
    await reindex(app_db, world.ns_a, stale.document_id)
    foreign = await make_document(app_db, world.ns_b, foreign_col, "f", [FACT])
    outside = await make_document(app_db, world.ns_a, other, "o", [FACT])
    candidates = {
        "unknown": uuid.uuid4(),
        "other_namespace": foreign.chunk_ids[0],
        "outside_allow_list": outside.chunk_ids[0],
        "stale": stale.chunk_ids[0],
    }
    assert REGISTRATION.prevalidate is not None

    # Act: the rejected chunk sits in the second task, next to a valid one.
    seen: dict[str, tuple[str, str, dict[str, Any]]] = {}
    for case, rejected in candidates.items():
        job_input = gen_input(("t1", own.chunk_ids), ("t2", (own.chunk_ids[0], rejected)))
        with pytest.raises(QumindError) as raised:
            await REGISTRATION.prevalidate(factory.for_prevalidate(world.ns_a), job_input)
        error = raised.value
        assert error.data == {"reason": "chunk_not_found", "chunk_ids": [str(rejected)]}, case
        seen[case] = (error.code, error.message, {**error.data, "chunk_ids": ["<id>"]})

    # Assert: code, message and data are the same in every case, apart from the ID sent.
    assert len(set(map(repr, seen.values()))) == 1
    assert next(iter(seen.values()))[0] == "invalid_job_input"
    assert server.requests == ()


async def test_prevalidate_accepts_own_served_chunks_in_every_language(
    app_db: Database, world: World, factory: PipelineContextFactory, server: FakeModelServer
) -> None:
    allowed = await make_collection(app_db, world.ns_a, "allowed")
    english = await make_document(app_db, world.ns_a, allowed, "en", [FACT, "More text."])
    indonesian = await make_document(app_db, world.ns_a, allowed, "id", [FAKTA])
    assert REGISTRATION.prevalidate is not None

    await REGISTRATION.prevalidate(
        factory.for_prevalidate(world.ns_a),
        gen_input(("en", english.chunk_ids), ("id", indonesian.chunk_ids)),
    )

    assert server.requests == ()


async def test_prevalidate_sums_stored_token_counts_per_task(
    app_db: Database, world: World, factory: PipelineContextFactory
) -> None:
    allowed = await make_collection(app_db, world.ns_a, "allowed")
    doc = await make_document(app_db, world.ns_a, allowed, "d", [FACT, FAKTA], token_count=300)
    settings = GroundedGenerationSettings(  # 500 tokens after the 0% margin
        _env_file=None,  # type: ignore[call-arg]  # pydantic-settings init kwarg
        max_context_tokens=500,
        context_safety_margin_percent=0,
    )
    registration = build_registration(settings)
    assert registration.prevalidate is not None

    with pytest.raises(QumindError) as raised:
        await registration.prevalidate(
            factory.for_prevalidate(world.ns_a), gen_input(("t1", doc.chunk_ids))
        )

    assert raised.value.data == {
        "reason": "context_too_large",
        "task_key": "t1",
        "tokens": 600,
        "budget_tokens": 500,
    }


async def test_run_against_database_derives_provenance_and_meters_both_roles(
    app_db: Database,
    world: World,
    factory: PipelineContextFactory,
    recorder: RecordingRecorder,
) -> None:
    allowed = await make_collection(app_db, world.ns_a, "allowed")
    english = await make_document(app_db, world.ns_a, allowed, "en", [FACT])
    indonesian = await make_document(app_db, world.ns_a, allowed, "id", [FAKTA])
    heat = await make_topic(
        app_db, world.ns_a, allowed, "boiling point", {english.chunk_ids[0]: 1.0}
    )

    output = await REGISTRATION.run(
        factory.for_attempt(world.ns_a, uuid.uuid4(), 1),
        gen_input(("en", english.chunk_ids), ("id", indonesian.chunk_ids)),
    )

    en, ind = output.tasks
    assert [r.source_chunk_ids for r in en.results] == [english.chunk_ids] * 2
    assert {r.topic_ids for r in en.results} == {(heat,)}
    assert {r.document_keys for r in en.results} == {("en",)}
    assert {r.document_keys for r in ind.results} == {("id",)}
    assert {r.grounding.status for r in (*en.results, *ind.results)} == {"supported"}
    assert output.prompt_version == "grounded_generation.v1"
    roles = sorted(e.role.value for e in recorder.events)
    assert roles == ["generator"] * 2 + ["verifier"] * 4


async def test_chunk_reindexed_after_submission_fails_run_before_any_model_call(
    app_db: Database, world: World, factory: PipelineContextFactory, server: FakeModelServer
) -> None:
    allowed = await make_collection(app_db, world.ns_a, "allowed")
    doc = await make_document(app_db, world.ns_a, allowed, "d", [FACT], content_hash="v1")
    job_input = gen_input(("t1", doc.chunk_ids))
    assert REGISTRATION.prevalidate is not None
    await REGISTRATION.prevalidate(factory.for_prevalidate(world.ns_a), job_input)
    await reindex(app_db, world.ns_a, doc.document_id)

    with pytest.raises(ChunksUnavailable) as raised:
        await REGISTRATION.run(factory.for_attempt(world.ns_a, uuid.uuid4(), 1), job_input)

    assert raised.value.data == {"chunk_ids": [str(doc.chunk_ids[0])]}
    assert server.requests == ()


async def test_run_rejects_mixed_citation_and_splits_verifier_rejections(
    app_db: Database,
    world: World,
    factory: PipelineContextFactory,
    server: FakeModelServer,
) -> None:
    allowed = await make_collection(app_db, world.ns_a, "allowed")
    doc = await make_document(app_db, world.ns_a, allowed, "d", [FACT, UNRELATED, DENIAL])
    server.script(
        GENERATOR_MODEL,
        {
            "items": [
                {"data": {"statement": FACT}, "cited_source_ids": ["S1"]},
                {"data": {"statement": FACT}, "cited_source_ids": ["S1", "S99"]},
                {"data": {"statement": FACT}, "cited_source_ids": ["S2"]},
                {"data": {"statement": FACT}, "cited_source_ids": ["S3"]},
            ]
        },
    )

    output = await REGISTRATION.run(
        factory.for_attempt(world.ns_a, uuid.uuid4(), 1),
        gen_input(("t1", doc.chunk_ids), count=4),
    )

    [task_result] = output.tasks
    assert [r.source_chunk_ids for r in task_result.results] == [(doc.chunk_ids[0],)]
    assert [(r.index, r.reason) for r in task_result.rejected] == [
        (1, "citation_outside_context"),
        (2, "insufficient"),
        (3, "unsupported"),
    ]
