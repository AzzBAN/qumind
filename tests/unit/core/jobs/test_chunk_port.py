"""``DbChunks``: chunk read by ID inside the job's namespace, and its wiring (plan P2B-02a)."""

import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import cast

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.config import TopicSettings
from qumind.core.db.rls import RlsContext
from qumind.core.jobs.context import DbChunks, PipelineContextFactory, RecorderSource
from qumind.core.llm.gateway import ModelGateway
from qumind.core.retrieval.schemas import ChunksByIds, RetrievalScope
from qumind.core.retrieval.targeted import TargetedRetriever
from qumind.core.topics.service import TopicService

NAMESPACE_ID = uuid.UUID("11111111-1111-1111-1111-111111111111")
OTHER_NAMESPACE_ID = uuid.UUID("22222222-2222-2222-2222-222222222222")
COLLECTION_ID = uuid.UUID("33333333-3333-3333-3333-333333333333")
CHUNK_A = uuid.UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
CHUNK_B = uuid.UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")
MODEL = "embed-v1"


class FakeUnitOfWork:
    def __init__(self) -> None:
        self.contexts: list[RlsContext] = []

    @asynccontextmanager
    async def unit_of_work(self, context: RlsContext) -> AsyncIterator[AsyncSession]:
        self.contexts.append(context)
        yield object()  # type: ignore[misc]  # the fake repo never touches the session


class FakeChunkRepo:
    def __init__(self) -> None:
        self.calls: list[tuple[RetrievalScope, tuple[uuid.UUID, ...]]] = []

    async def chunks_by_ids(
        self, session: AsyncSession, scope: RetrievalScope, chunk_ids: Sequence[uuid.UUID]
    ) -> ChunksByIds:
        self.calls.append((scope, tuple(chunk_ids)))
        return ChunksByIds(chunks=(), missing=tuple(chunk_ids))


class NoRecorders:
    def recorder_for(self, source: object) -> object:
        return object()


def _scope(namespace_id: uuid.UUID = NAMESPACE_ID) -> RetrievalScope:
    return RetrievalScope(
        namespace_id=namespace_id, collection_ids=(COLLECTION_ID,), embedding_model=MODEL
    )


def _port() -> tuple[DbChunks, FakeUnitOfWork, FakeChunkRepo]:
    db, repo = FakeUnitOfWork(), FakeChunkRepo()
    return DbChunks(db, NAMESPACE_ID, repo), db, repo


async def test_chunk_port_reads_in_its_own_namespace_context() -> None:
    port, db, repo = _port()

    result = await port.by_ids(_scope(), [CHUNK_B, CHUNK_A])

    assert db.contexts == [RlsContext(namespace_id=NAMESPACE_ID)]
    assert repo.calls == [(_scope(), (CHUNK_B, CHUNK_A))]
    assert result.missing == (CHUNK_B, CHUNK_A)


async def test_chunk_port_with_no_ids_opens_no_transaction() -> None:
    port, db, repo = _port()

    result = await port.by_ids(_scope(), [])

    assert result == ChunksByIds(chunks=(), missing=())
    assert db.contexts == []
    assert repo.calls == []


async def test_chunk_port_refuses_a_scope_of_another_namespace() -> None:
    port, db, _ = _port()

    with pytest.raises(ValueError, match="namespace other than the job's"):
        await port.by_ids(_scope(OTHER_NAMESPACE_ID), [CHUNK_A])

    assert db.contexts == []


def _factory() -> PipelineContextFactory:
    return PipelineContextFactory(
        db=FakeUnitOfWork(),
        gateway=cast("ModelGateway", object()),
        recorders=cast("RecorderSource", NoRecorders()),
        targeted=TargetedRetriever(TopicService(TopicSettings())),
        embedding_model=MODEL,
    )


@pytest.mark.parametrize("kind", ["attempt", "prevalidate"])
def test_context_factory_wires_a_chunk_port_bound_to_the_job_namespace(kind: str) -> None:
    factory = _factory()

    ctx = (
        factory.for_attempt(NAMESPACE_ID, uuid.uuid4(), 1)
        if kind == "attempt"
        else factory.for_prevalidate(NAMESPACE_ID)
    )

    assert isinstance(ctx.chunks, DbChunks)
    assert ctx.chunks.namespace_id == NAMESPACE_ID
