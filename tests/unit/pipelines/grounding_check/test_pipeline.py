"""The ``grounding_check`` pipeline over fake ports and the fake verifier (plan P2B-04)."""

import sys
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import EntryPoint
from typing import Any

import httpx
import pytest

from qumind.core.config import ModelRole
from qumind.core.errors import InvalidInputError
from qumind.core.jobs.errors import (
    ChunksUnavailable,
    CollectionKeysEmpty,
    CollectionKeysNotFound,
    JobCancelled,
)
from qumind.core.jobs.models import JobStatus
from qumind.core.jobs.pipeline import PipelineContext
from qumind.core.jobs.registry import ENTRY_POINT_GROUP, PipelineRegistry
from qumind.core.jobs.runner import JobRunner, RunOutcome
from qumind.core.jobs.schemas import JobRead
from qumind.core.jobs.tasks import RetryDelays
from qumind.core.llm.errors import ModelUnavailable, PromptFileInvalid
from qumind.core.llm.prompt_manifest import PromptManifest
from qumind.core.observability import get_logger
from qumind.core.retrieval.schemas import (
    ChunksByIds,
    RetrievalScope,
    RetrievedChunk,
    ServedChunk,
)
from qumind.pipelines.grounding_check.config import GroundingCheckSettings
from qumind.pipelines.grounding_check.pipeline import REGISTRATION, build_registration
from qumind.pipelines.grounding_check.schemas import GroundingCheckInput, GroundingCheckOutput
from tests.fakes.model_server import FakeModelServer, HttpError
from tests.fakes.responders import SchemaResponder, parse_source_blocks
from tests.fakes.verifier import VerifierResponder
from tests.unit.core.jobs.test_job_runner import FakeLifecycle, FakeStatus
from tests.unit.core.jobs.test_pipeline_context import FakeNamespaceStatus, FakeRetrieval
from tests.unit.core.llm.conftest import RecordingRecorder, make_gateway, role

NAMESPACE_ID = uuid.UUID("11111111-1111-1111-1111-111111111111")
JOB_ID = uuid.UUID("22222222-2222-2222-2222-222222222222")
COLLECTION_ID = uuid.UUID("33333333-3333-3333-3333-333333333333")
EMBEDDING_MODEL = "embed-v1"
VERIFIER_MODEL = "fake-verifier"
GENERATOR_MODEL = "fake-generator"
PIPELINE_MODULE = "qumind.pipelines.grounding_check.pipeline"

BOILING_ID = uuid.uuid4()
OCEAN_ID = uuid.uuid4()
MENDIDIH_ID = uuid.uuid4()
TEXTS = {
    BOILING_ID: "Water boils at 100 degrees Celsius at sea level.",
    OCEAN_ID: "The Pacific is the largest ocean on Earth.",
    MENDIDIH_ID: "Air mendidih pada suhu 100 derajat Celsius di permukaan laut.",
}


# --- fakes ---------------------------------------------------------------------------------


def served(chunk_id: uuid.UUID, text: str, token_count: int) -> ServedChunk:
    chunk = RetrievedChunk(
        chunk_id=chunk_id,
        collection_id=COLLECTION_ID,
        document_id=uuid.uuid4(),
        document_key="doc",
        ordinal=0,
        text=text,
        token_count=token_count,
        heading_trail=(),
        path_keys=(),
        page_start=None,
        page_end=None,
    )
    return ServedChunk(chunk=chunk, topic_ids=())


class FakeChunks:
    """Serves ``texts``; ``token_count`` is the word count unless overridden."""

    def __init__(
        self, texts: Mapping[uuid.UUID, str], *, token_counts: Mapping[uuid.UUID, int] | None = None
    ) -> None:
        self.texts = dict(texts)
        self._tokens = dict(token_counts or {})
        self.calls: list[tuple[RetrievalScope, tuple[uuid.UUID, ...]]] = []

    async def by_ids(self, scope: RetrievalScope, chunk_ids: Sequence[uuid.UUID]) -> ChunksByIds:
        requested = tuple(dict.fromkeys(chunk_ids))
        self.calls.append((scope, requested))
        found = tuple(
            served(i, self.texts[i], self._tokens.get(i, len(self.texts[i].split())))
            for i in requested
            if i in self.texts
        )
        return ChunksByIds(chunks=found, missing=tuple(i for i in requested if i not in self.texts))


class FakeCollections:
    def __init__(self, known: Mapping[str, uuid.UUID]) -> None:
        self._known = dict(known)

    async def ids_by_key(self, keys: Sequence[str]) -> Mapping[str, uuid.UUID]:
        if not keys:
            raise CollectionKeysEmpty
        requested = list(dict.fromkeys(keys))
        missing = [k for k in requested if k not in self._known]
        if missing:
            raise CollectionKeysNotFound(missing)
        return {k: self._known[k] for k in requested}

    async def ids_for_keys(self, keys: Sequence[str]) -> tuple[uuid.UUID, ...]:
        return tuple((await self.ids_by_key(keys)).values())


@dataclass
class Rig:
    server: FakeModelServer
    chunks: FakeChunks
    recorder: RecordingRecorder
    ctx: PipelineContext


@pytest.fixture
def server() -> FakeModelServer:
    return FakeModelServer(
        chat_models={VERIFIER_MODEL: VerifierResponder(), GENERATOR_MODEL: SchemaResponder()}
    )


@pytest.fixture
async def client(server: FakeModelServer) -> AsyncIterator[httpx.AsyncClient]:
    async with server.client(timeout=None) as c:
        yield c


def make_rig(
    server: FakeModelServer,
    client: httpx.AsyncClient,
    *,
    chunks: FakeChunks | None = None,
    is_purging: bool = False,
) -> Rig:
    gateway = make_gateway(
        client,
        {ModelRole.VERIFIER: role(VERIFIER_MODEL), ModelRole.GENERATOR: role(GENERATOR_MODEL)},
    )
    store = chunks or FakeChunks(TEXTS)
    recorder = RecordingRecorder()
    ctx = PipelineContext(
        namespace_id=NAMESPACE_ID,
        job_id=JOB_ID,
        gateway=gateway,
        retrieval=FakeRetrieval([]),
        recorder=recorder,
        logger=get_logger("test").bind(job_id=str(JOB_ID)),
        namespace_status=FakeNamespaceStatus(is_purging=is_purging),
        collections=FakeCollections({"handbook": COLLECTION_ID}),
        chunks=store,
        embedding_model=EMBEDDING_MODEL,
    )
    return Rig(server, store, recorder, ctx)


@pytest.fixture
def rig(server: FakeModelServer, client: httpx.AsyncClient) -> Rig:
    return make_rig(server, client)


def item(key: str, claim: str, *chunk_ids: uuid.UUID) -> dict[str, Any]:
    return {"item_key": key, "claim": claim, "chunk_ids": [str(i) for i in chunk_ids]}


def job_input(*items: dict[str, Any], keys: Sequence[str] = ("handbook",)) -> GroundingCheckInput:
    return GroundingCheckInput.model_validate({"collection_keys": list(keys), "items": list(items)})


SUPPORTED = item("i1", "Water boils at 100 degrees Celsius at sea level", BOILING_ID, OCEAN_ID)
CONTRADICTED = item("i2", "Air tidak mendidih pada suhu 100 derajat Celsius", MENDIDIH_ID)
UNRELATED = item("i3", "Mount Everest is the tallest mountain", OCEAN_ID)


# --- run ------------------------------------------------------------------------------------


async def test_run_returns_one_verdict_per_item_in_input_order(rig: Rig) -> None:
    output = await REGISTRATION.run(rig.ctx, job_input(SUPPORTED, CONTRADICTED, UNRELATED))

    assert [(r.item_key, r.verdict) for r in output.items] == [
        ("i1", "supported"),
        ("i2", "unsupported"),
        ("i3", "insufficient"),
    ]
    assert output.items[0].relied_on_chunk_ids == (BOILING_ID,)
    assert output.items[1].relied_on_chunk_ids == (MENDIDIH_ID,)
    assert output.items[2].relied_on_chunk_ids == ()


async def test_verifier_never_sees_chunks_outside_the_item(rig: Rig) -> None:
    await REGISTRATION.run(rig.ctx, job_input(SUPPORTED, CONTRADICTED))

    seen = {}
    for request in rig.server.requests:
        blocks = parse_source_blocks(str(request.body["messages"][-1]["content"]))
        claim = next(b.text.strip() for b in blocks if b.id == "claim")
        seen[claim] = sorted(b.text.strip() for b in blocks if b.id != "claim")
    assert seen == {
        SUPPORTED["claim"]: sorted([TEXTS[BOILING_ID], TEXTS[OCEAN_ID]]),
        CONTRADICTED["claim"]: [TEXTS[MENDIDIH_ID]],
    }


async def test_run_uses_the_verifier_role_and_meters_every_call(rig: Rig) -> None:
    await REGISTRATION.run(rig.ctx, job_input(SUPPORTED, UNRELATED))

    assert {r.model for r in rig.server.requests} == {VERIFIER_MODEL}
    assert [e.role for e in rig.recorder.events] == [ModelRole.VERIFIER] * 2


async def test_run_reads_chunks_once_in_the_resolved_scope_without_path_prefix(rig: Rig) -> None:
    await REGISTRATION.run(rig.ctx, job_input(SUPPORTED, UNRELATED))

    [(scope, ids)] = rig.chunks.calls
    assert scope.namespace_id == NAMESPACE_ID
    assert scope.collection_ids == (COLLECTION_ID,)
    assert scope.embedding_model == EMBEDDING_MODEL
    assert scope.path_prefix == ()
    assert ids == (BOILING_ID, OCEAN_ID)


async def test_prompt_version_in_output(rig: Rig) -> None:
    output = await REGISTRATION.run(rig.ctx, job_input(SUPPORTED))

    dumped = GroundingCheckOutput.model_validate(output).model_dump(mode="json")
    assert dumped["prompt_version"] == "grounding_check.v1"
    assert dumped["items"][0]["relied_on_chunk_ids"] == [str(BOILING_ID)]


async def test_chunk_stale_at_run_time_fails_chunks_unavailable(
    server: FakeModelServer, client: httpx.AsyncClient
) -> None:
    rig = make_rig(server, client, chunks=FakeChunks({BOILING_ID: TEXTS[BOILING_ID]}))

    with pytest.raises(ChunksUnavailable) as raised:
        await REGISTRATION.run(rig.ctx, job_input(SUPPORTED))

    assert raised.value.code == "chunks_unavailable"
    assert raised.value.data == {"chunk_ids": [str(OCEAN_ID)]}
    assert server.requests == ()  # failed before any model call


async def test_collection_deleted_before_run_fails_chunks_unavailable(rig: Rig) -> None:
    with pytest.raises(ChunksUnavailable) as raised:
        await REGISTRATION.run(rig.ctx, job_input(SUPPORTED, keys=["handbook", "gone"]))

    assert raised.value.data == {"collection_keys": ["gone"]}


async def test_model_unavailable_bubbles_for_job_retry(
    server: FakeModelServer, client: httpx.AsyncClient
) -> None:
    registration = build_registration(GroundingCheckSettings(item_concurrency=2))
    rig = make_rig(server, client)
    server.script(VERIFIER_MODEL, *(HttpError(500) for _ in range(6)))

    with pytest.raises(ModelUnavailable):  # not an ExceptionGroup: the runner retries this
        await registration.run(rig.ctx, job_input(SUPPORTED, UNRELATED))


async def test_run_stops_at_checkpoint_when_namespace_is_purging(
    server: FakeModelServer, client: httpx.AsyncClient
) -> None:
    rig = make_rig(server, client, is_purging=True)

    with pytest.raises(JobCancelled):
        await REGISTRATION.run(rig.ctx, job_input(SUPPORTED))

    assert server.requests == ()


async def test_run_rechecks_limits(rig: Rig) -> None:
    registration = build_registration(GroundingCheckSettings(max_items=1))

    with pytest.raises(InvalidInputError) as raised:
        await registration.run(rig.ctx, job_input(SUPPORTED, UNRELATED))

    assert raised.value.data["reason"] == "too_many_items"


# --- prevalidate ----------------------------------------------------------------------------


async def test_prevalidate_accepts_valid_input_without_any_model_call(rig: Rig) -> None:
    assert REGISTRATION.prevalidate is not None

    await REGISTRATION.prevalidate(rig.ctx, job_input(SUPPORTED, CONTRADICTED))

    assert rig.server.requests == ()
    assert rig.recorder.events == []


async def test_prevalidate_rejects_unknown_chunk_as_chunk_not_found(rig: Rig) -> None:
    unknown = uuid.uuid4()
    assert REGISTRATION.prevalidate is not None

    with pytest.raises(InvalidInputError) as raised:
        await REGISTRATION.prevalidate(
            rig.ctx, job_input(SUPPORTED, item("i2", "Claim", unknown, BOILING_ID))
        )

    assert raised.value.code == "invalid_job_input"
    assert raised.value.data == {"reason": "chunk_not_found", "chunk_ids": [str(unknown)]}


@pytest.mark.parametrize(
    ("keys", "reason"),
    [([], "collection_keys_empty"), (["handbook", "nope"], "collection_keys_not_found")],
)
async def test_prevalidate_rejects_bad_collection_keys(
    rig: Rig, keys: list[str], reason: str
) -> None:
    assert REGISTRATION.prevalidate is not None

    with pytest.raises(InvalidInputError) as raised:
        await REGISTRATION.prevalidate(rig.ctx, job_input(SUPPORTED, keys=keys))

    assert raised.value.code == "invalid_job_input"
    assert raised.value.data["reason"] == reason


LIMITS = GroundingCheckSettings(
    max_items=2,
    max_chunks_per_item=2,
    max_claim_chars=20,
    max_collection_keys=1,
    max_source_tokens_per_item=10,
)


@pytest.mark.parametrize(
    ("raw", "reason", "detail"),
    [
        (
            job_input(
                item("a", "c", BOILING_ID), item("b", "c", OCEAN_ID), item("d", "c", OCEAN_ID)
            ),
            "too_many_items",
            {"max_items": 2},
        ),
        (
            job_input(item("a", "c", BOILING_ID, OCEAN_ID, MENDIDIH_ID)),
            "too_many_chunks",
            {"item_key": "a", "max_chunks_per_item": 2},
        ),
        (
            job_input(item("a", "x" * 21, OCEAN_ID)),
            "claim_too_long",
            {"item_key": "a", "rule": "too_long", "max_claim_chars": 20},
        ),
        (
            job_input(item("a", "bad\x07claim", OCEAN_ID)),
            "claim_invalid",
            {"item_key": "a", "rule": "invalid_character"},
        ),
        (
            job_input(item("a", "c", OCEAN_ID), keys=["handbook", "other"]),
            "too_many_collection_keys",
            {"max_collection_keys": 1},
        ),
        (
            job_input(item("a", "c", OCEAN_ID), item("a", "d", BOILING_ID)),
            "duplicate_item_key",
            {"item_key": "a"},
        ),
        (
            job_input(item("a", "c", BOILING_ID, OCEAN_ID)),
            "context_too_large",
            {"item_key": "a", "tokens": 17, "max_source_tokens_per_item": 10},
        ),
    ],
    ids=["items", "chunks", "claim_length", "claim_chars", "collections", "duplicate", "context"],
)
async def test_items_over_limit_rejected_at_submission(
    rig: Rig, raw: GroundingCheckInput, reason: str, detail: dict[str, Any]
) -> None:
    registration = build_registration(LIMITS)
    assert registration.prevalidate is not None

    with pytest.raises(InvalidInputError) as raised:
        await registration.prevalidate(rig.ctx, raw)

    assert raised.value.data == {"reason": reason, **detail}
    assert rig.server.requests == ()


# --- input schema and registration ----------------------------------------------------------


def test_duplicate_chunk_ids_in_an_item_are_read_once() -> None:
    parsed = job_input(item("a", "c", OCEAN_ID, OCEAN_ID, BOILING_ID))

    assert parsed.items[0].chunk_ids == (OCEAN_ID, BOILING_ID)


@pytest.mark.parametrize(
    "bad_item",
    [
        {"item_key": "a", "claim": "c", "chunk_ids": []},
        {"item_key": "", "claim": "c", "chunk_ids": [str(OCEAN_ID)]},
        {"item_key": "a", "claim": "", "chunk_ids": [str(OCEAN_ID)]},
        {"item_key": "a", "claim": "c", "chunk_ids": ["not-a-uuid"]},
        {"item_key": "a", "claim": "c", "chunk_ids": [str(OCEAN_ID)], "extra": 1},
    ],
)
def test_input_schema_rejects_malformed_items(bad_item: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="validation error"):
        GroundingCheckInput.model_validate({"collection_keys": ["k"], "items": [bad_item]})


def test_input_schema_carries_no_deployment_specific_limit() -> None:
    schema = str(GroundingCheckInput.model_json_schema())

    assert "maxItems" not in schema
    assert "'maxLength': 2000" not in schema


def test_settings_read_the_grounding_check_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUMIND_GROUNDING_CHECK_MAX_ITEMS", "7")

    assert GroundingCheckSettings(_env_file=None).max_items == 7  # type: ignore[call-arg]  # pydantic-settings init kwarg


def test_default_limits_match_the_spec() -> None:
    settings = GroundingCheckSettings(_env_file=None)  # type: ignore[call-arg]  # pydantic-settings init kwarg

    assert (settings.max_items, settings.max_claim_chars, settings.max_chunks_per_item) == (
        50,
        2000,
        20,
    )


def test_entry_point_registers_grounding_check() -> None:
    registry = PipelineRegistry.from_entry_points()

    registration = registry.get("grounding_check")
    assert registration.input_schema is GroundingCheckInput
    assert registration.output_schema is GroundingCheckOutput
    assert registration.required_roles == frozenset({ModelRole.VERIFIER})


async def test_grounding_check_unrepairable_reply_fails_whole_job(
    server: FakeModelServer, client: httpx.AsyncClient
) -> None:
    # Arrange: item 1 succeeds cleanly, item 2 gets 1 invalid reply + 2 invalid repairs.
    # D39: an unrepairable verifier reply fails the whole job with structured_output_invalid
    # and is not retried (no partial output is returned).
    registration = build_registration(GroundingCheckSettings(item_concurrency=1))
    rig = make_rig(server, client)
    server.script(
        VERIFIER_MODEL,
        {
            "verdict": "supported",
            "reason": "The passage supports it.",
            "relied_on_source_ids": ["S1"],
        },
        "not json",
        "still not json",
        "broken again",
    )
    registry = PipelineRegistry()
    registry.register(registration)
    now = datetime(2026, 11, 20, tzinfo=UTC)
    raw_input = job_input(SUPPORTED, UNRELATED).model_dump(mode="json")
    job = JobRead(
        id=JOB_ID,
        namespace_id=NAMESPACE_ID,
        pipeline="grounding_check",
        idempotency_key="k-unrepairable",
        status=JobStatus.QUEUED,
        input=raw_input,
        attempts=0,
        created_at=now,
        updated_at=now,
    )
    lifecycle = FakeLifecycle(job)
    runner = JobRunner(
        jobs=lifecycle,
        registry=registry,
        contexts=lambda _ns, _jid, _att: rig.ctx,
        namespace_status=FakeStatus(purging=False),
        max_attempts=3,
        timeout_s=60.0,
        retry_delays=RetryDelays(base_s=1.0, max_s=10.0, jitter=lambda _: 0.0),
    )

    # Act
    outcome = await runner.run(NAMESPACE_ID, JOB_ID)

    # Assert: failed on attempt 1 with structured_output_invalid, not retried, no partial output.
    assert outcome is RunOutcome.FAILED
    assert lifecycle.job.status is JobStatus.FAILED
    assert lifecycle.job.attempts == 1
    assert lifecycle.job.output is None
    assert lifecycle.job.error is not None
    assert lifecycle.job.error["code"] == "structured_output_invalid"
    assert lifecycle.job.error["data"] == {"role": "verifier", "attempts": 3}
    assert len(server.requests) == 4  # 1 valid item + 1 invalid + 2 repairs


def test_prompt_bundle_mismatch_stops_registry_loading_at_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange: a committed manifest whose bundle no longer matches the code's PROMPT_VERSION,
    # and a fresh import of the pipeline module, as at process startup.
    bumped = PromptManifest(bundle="grounding_check", version=2, prompts={"verify_claim": 1})
    monkeypatch.setattr(PromptManifest, "from_package", classmethod(lambda cls, _pkg: bumped))
    monkeypatch.delitem(sys.modules, PIPELINE_MODULE)
    point = EntryPoint(
        name="grounding_check", value=f"{PIPELINE_MODULE}:REGISTRATION", group=ENTRY_POINT_GROUP
    )

    # Act / Assert: the engine fault escapes unwrapped (not a PipelineLoadError), so the
    # worker or API refuses to start rather than serving a pipeline with the wrong prompts.
    with pytest.raises(PromptFileInvalid) as raised:
        PipelineRegistry.from_entry_points([point])

    assert raised.value.reason == "bundle_mismatch"
