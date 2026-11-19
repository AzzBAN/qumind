"""``PipelineContext``: checkpoint and the echo pipeline running against it."""

import uuid
from collections.abc import Mapping, Sequence

import httpx
import pytest

from qumind.core.config import ModelRetrySettings
from qumind.core.jobs.errors import JobCancelled
from qumind.core.jobs.pipeline import PipelineContext
from qumind.core.llm.gateway import ModelGateway
from qumind.core.observability import get_logger
from qumind.core.retrieval.budget import TokenBudget
from qumind.core.retrieval.schemas import (
    ChunksByIds,
    RetrievalMetadata,
    RetrievalScope,
    RetrievedChunk,
    RetrievedContext,
    UsableTopics,
)
from qumind.core.usage_types import ModelCallUsage
from tests.fakes.echo_pipeline import ECHO_PIPELINE, EchoInput

NAMESPACE_ID = uuid.UUID("11111111-1111-1111-1111-111111111111")
MODEL = "embed-v1"
JOB_ID = uuid.UUID("22222222-2222-2222-2222-222222222222")
COLLECTION_ID = uuid.UUID("33333333-3333-3333-3333-333333333333")


def _chunk(chunk_id: uuid.UUID) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        collection_id=COLLECTION_ID,
        document_id=uuid.uuid4(),
        document_key="doc",
        ordinal=0,
        text="text",
        token_count=3,
        heading_trail=(),
        path_keys=(),
        page_start=None,
        page_end=None,
    )


class FakeRetrieval:
    def __init__(self, chunk_ids: Sequence[uuid.UUID]) -> None:
        self._ids = tuple(chunk_ids)
        self.scopes: list[RetrievalScope] = []

    async def plan(
        self,
        scope: RetrievalScope,
        budget: TokenBudget,
        *,
        recent_topic_ids: Sequence[uuid.UUID] = (),
        max_groups: int | None = None,
    ) -> RetrievedContext:
        self.scopes.append(scope)
        chunks = tuple(_chunk(i) for i in self._ids)
        meta = RetrievalMetadata(strategy="full_scope", chunk_count=len(chunks), token_count=3)
        return RetrievedContext(chunks=chunks, metadata=meta)

    async def full_scope(self, scope: RetrievalScope, budget: TokenBudget) -> RetrievedContext:
        raise NotImplementedError

    async def coverage(
        self,
        scope: RetrievalScope,
        budget: TokenBudget,
        *,
        recent_topic_ids: Sequence[uuid.UUID] = (),
        max_groups: int | None = None,
    ) -> RetrievedContext:
        raise NotImplementedError

    async def targeted(
        self, scope: RetrievalScope, topic_ids: Sequence[uuid.UUID], budget: TokenBudget
    ) -> RetrievedContext:
        raise NotImplementedError

    async def usable_topics(
        self, scope: RetrievalScope, topic_ids: Sequence[uuid.UUID]
    ) -> UsableTopics:
        raise NotImplementedError


class FakeCollections:
    def __init__(self, known: dict[str, uuid.UUID] | None = None) -> None:
        self._known = known or {}

    async def ids_for_keys(self, keys: Sequence[str]) -> tuple[uuid.UUID, ...]:
        return tuple(self._known[k] for k in dict.fromkeys(keys))

    async def ids_by_key(self, keys: Sequence[str]) -> Mapping[str, uuid.UUID]:
        return {k: self._known[k] for k in dict.fromkeys(keys)}


class FakeChunks:
    async def by_ids(self, scope: RetrievalScope, chunk_ids: Sequence[uuid.UUID]) -> ChunksByIds:
        return ChunksByIds(chunks=(), missing=tuple(chunk_ids))


class FakeNamespaceStatus:
    def __init__(self, *, is_purging: bool) -> None:
        self.purging = is_purging
        self.calls = 0

    async def is_purging(self, namespace_id: uuid.UUID) -> bool:
        assert namespace_id == NAMESPACE_ID
        self.calls += 1
        return self.purging


class NullRecorder:
    async def record(self, usage: ModelCallUsage) -> None:
        return None


async def _context(
    retrieval: FakeRetrieval,
    status: FakeNamespaceStatus,
    collections: FakeCollections | None = None,
) -> tuple[PipelineContext, httpx.AsyncClient]:
    client = httpx.AsyncClient()
    gateway = ModelGateway(models={}, retry=ModelRetrySettings(), client=client)
    ctx = PipelineContext(
        namespace_id=NAMESPACE_ID,
        job_id=JOB_ID,
        gateway=gateway,
        retrieval=retrieval,
        recorder=NullRecorder(),
        logger=get_logger("test").bind(job_id=str(JOB_ID)),
        namespace_status=status,
        collections=collections or FakeCollections(),
        chunks=FakeChunks(),
        embedding_model=MODEL,
    )
    return ctx, client


async def test_echo_pipeline_runs_with_context() -> None:
    ids = [uuid.uuid4(), uuid.uuid4()]
    retrieval = FakeRetrieval(ids)
    ctx, client = await _context(retrieval, FakeNamespaceStatus(is_purging=False))
    job_input = ECHO_PIPELINE.input_schema.model_validate(
        EchoInput(collection_ids=(COLLECTION_ID,), embedding_model="m").model_dump(mode="json")
    )

    output = await ECHO_PIPELINE.run(ctx, job_input)
    await client.aclose()

    assert output.chunk_ids == tuple(ids)
    assert retrieval.scopes[0].namespace_id == NAMESPACE_ID
    assert retrieval.scopes[0].collection_ids == (COLLECTION_ID,)


async def test_checkpoint_returns_when_namespace_active() -> None:
    status = FakeNamespaceStatus(is_purging=False)
    ctx, client = await _context(FakeRetrieval([]), status)

    await ctx.checkpoint()
    await client.aclose()

    assert status.calls == 1


async def test_checkpoint_raises_when_namespace_purging() -> None:
    ctx, client = await _context(FakeRetrieval([]), FakeNamespaceStatus(is_purging=True))

    with pytest.raises(JobCancelled):
        await ctx.checkpoint()
    await client.aclose()


async def test_echo_pipeline_stops_at_checkpoint_when_purging() -> None:
    retrieval = FakeRetrieval([uuid.uuid4()])
    ctx, client = await _context(retrieval, FakeNamespaceStatus(is_purging=True))
    job_input = EchoInput(collection_ids=(COLLECTION_ID,), embedding_model="m")

    with pytest.raises(JobCancelled):
        await ECHO_PIPELINE.run(ctx, job_input)
    await client.aclose()

    assert retrieval.scopes == []


async def test_context_exposes_active_embedding_model() -> None:
    ctx, client = await _context(FakeRetrieval([]), FakeNamespaceStatus(is_purging=False))
    await client.aclose()

    assert ctx.embedding_model == MODEL


async def test_context_scope_uses_job_namespace_and_active_model() -> None:
    ctx, client = await _context(FakeRetrieval([]), FakeNamespaceStatus(is_purging=False))
    await client.aclose()

    scope = ctx.scope((COLLECTION_ID, COLLECTION_ID), path_prefix=("unit-1",))

    assert scope.namespace_id == NAMESPACE_ID
    assert scope.embedding_model == MODEL
    assert scope.collection_ids == (COLLECTION_ID,)
    assert scope.path_prefix == ("unit-1",)


async def test_echo_prevalidate_resolves_collection_keys_through_the_port() -> None:
    known = {"c1": COLLECTION_ID}
    ctx, client = await _context(
        FakeRetrieval([]), FakeNamespaceStatus(is_purging=False), FakeCollections(known)
    )
    await client.aclose()
    assert ECHO_PIPELINE.prevalidate is not None
    job_input = EchoInput(
        collection_ids=(COLLECTION_ID,), embedding_model="m", collection_keys=("c1",)
    )

    await ECHO_PIPELINE.prevalidate(ctx, job_input)  # resolves without raising
    with pytest.raises(KeyError):  # the fake port is consulted for an unknown key
        await ECHO_PIPELINE.prevalidate(
            ctx, job_input.model_copy(update={"collection_keys": ("nope",)})
        )
