"""``RetrievalOperations`` internals: stale-chunk retry and collection key mapping (P2B-02b)."""

import datetime as dt
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any, cast

import pytest
import structlog
from structlog.testing import capture_logs

from qumind.core.config import RetrievalSettings
from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.errors import InvalidInputError, InvalidRequestError
from qumind.core.jobs.errors import InvalidRetrievalRequest
from qumind.core.jobs.pipeline import PipelineContext
from qumind.core.jobs.retrievals import RetrievalOperations, RetrievalQuery
from qumind.core.retrieval.budget import TokenBudget
from qumind.core.retrieval.schemas import (
    ChunksByIds,
    RetrievalMetadata,
    RetrievalScope,
    RetrievedChunk,
    RetrievedContext,
    ServedChunk,
)
from qumind.core.tenancy.models import NamespaceStatus
from qumind.core.tenancy.schemas import NamespaceRead

NAMESPACE_ID = uuid.UUID(int=1)
ALPHA = uuid.UUID(int=10)
BETA = uuid.UUID(int=11)


def _chunk(n: int, collection_id: uuid.UUID = ALPHA, tokens: int = 10) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.UUID(int=1000 + n),
        collection_id=collection_id,
        document_id=uuid.UUID(int=2000 + n),
        document_key=f"doc-{n}",
        ordinal=n,
        text=f"text {n}",
        token_count=tokens,
        heading_trail=(),
        path_keys=(),
        page_start=None,
        page_end=None,
    )


class FakeRetrieval:
    def __init__(self, chunks: Sequence[RetrievedChunk]) -> None:
        self.chunks = tuple(chunks)
        self.calls = 0

    async def full_scope(self, scope: RetrievalScope, budget: TokenBudget) -> RetrievedContext:
        self.calls += 1
        return RetrievedContext(
            chunks=self.chunks,
            metadata=RetrievalMetadata(
                strategy="full_scope",
                chunk_count=len(self.chunks),
                token_count=sum(c.token_count for c in self.chunks),
            ),
        )


class FakeCollections:
    """Resolves keys, returning IDs in reverse order of the keys to prove order independence."""

    def __init__(self, known: Mapping[str, uuid.UUID]) -> None:
        self._known = known

    async def ids_for_keys(self, keys: Sequence[str]) -> tuple[uuid.UUID, ...]:
        return tuple(self._known[k] for k in reversed(list(dict.fromkeys(keys))))

    async def ids_by_key(self, keys: Sequence[str]) -> Mapping[str, uuid.UUID]:
        return {k: self._known[k] for k in reversed(list(dict.fromkeys(keys)))}


class FakeChunks:
    """``missing_reads[i]`` is the set of chunk IDs missing on read ``i`` (empty after the end)."""

    def __init__(self, retrieval: FakeRetrieval, missing_reads: Sequence[set[uuid.UUID]]) -> None:
        self._retrieval = retrieval
        self._missing_reads = list(missing_reads)
        self.reads = 0

    async def by_ids(self, scope: RetrievalScope, chunk_ids: Sequence[uuid.UUID]) -> ChunksByIds:
        in_range = self.reads < len(self._missing_reads)
        missing = self._missing_reads[self.reads] if in_range else set()
        self.reads += 1
        known = {c.chunk_id: c for c in self._retrieval.chunks}
        return ChunksByIds(
            chunks=tuple(ServedChunk(known[i], ()) for i in chunk_ids if i not in missing),
            missing=tuple(i for i in chunk_ids if i in missing),
        )


class Rig:
    def __init__(
        self, chunks: Sequence[RetrievedChunk], missing_reads: Sequence[set[uuid.UUID]] = ()
    ) -> None:
        self.retrieval = FakeRetrieval(chunks)
        self.chunks = FakeChunks(self.retrieval, missing_reads)

    def for_prevalidate(self, namespace_id: uuid.UUID) -> PipelineContext:
        return PipelineContext(
            namespace_id=namespace_id,
            job_id=uuid.UUID(int=0),
            gateway=cast(Any, None),
            retrieval=cast(Any, self.retrieval),
            recorder=cast(Any, None),
            logger=structlog.get_logger().bind(request_id="req-1"),
            namespace_status=cast(Any, None),
            collections=FakeCollections({"alpha": ALPHA, "beta": BETA}),
            chunks=self.chunks,
            embedding_model="embedder-v1",
        )


class FakeDatabase:
    @asynccontextmanager
    async def unit_of_work(self, context: RlsContext) -> AsyncIterator[object]:
        yield object()


class FakeNamespaceLookup:
    async def get_by_external_key(
        self, session: object, client_app_id: uuid.UUID, key: str
    ) -> NamespaceRead:
        return NamespaceRead(
            id=NAMESPACE_ID,
            client_app_id=client_app_id,
            external_key=key,
            status=NamespaceStatus.ACTIVE,
            created_at=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
        )


def _operations(rig: Rig) -> RetrievalOperations:
    return RetrievalOperations(
        cast(Database, FakeDatabase()),
        rig,
        RetrievalSettings(max_collection_keys=5, max_tokens=1000),
        namespaces=cast(Any, FakeNamespaceLookup()),
    )


async def _retrieve(rig: Rig, keys: Sequence[str]) -> Any:
    query = RetrievalQuery(collection_keys=keys, strategy="full_scope")
    return await _operations(rig).retrieve(uuid.UUID(int=9), "ns", query)


async def test_chunk_missing_on_first_read_but_present_on_retry_is_returned() -> None:
    rig = Rig([_chunk(1), _chunk(2, tokens=30)], missing_reads=[{uuid.UUID(int=1002)}])

    result = await _retrieve(rig, ["alpha"])

    assert [c.ordinal for c in result.chunks] == [1, 2]
    assert result.total_tokens == 40
    assert rig.retrieval.calls == 2
    assert rig.chunks.reads == 2


async def test_chunk_still_missing_after_one_retry_is_dropped_and_warned_with_count() -> None:
    gone = {uuid.UUID(int=1002), uuid.UUID(int=1003)}
    rig = Rig([_chunk(1), _chunk(2, tokens=30), _chunk(3)], missing_reads=[gone, gone, gone])

    with capture_logs() as logs:
        result = await _retrieve(rig, ["alpha"])

    assert [c.ordinal for c in result.chunks] == [1]
    assert result.total_tokens == 10
    assert rig.retrieval.calls == 2  # exactly one retry
    assert rig.chunks.reads == 2
    warnings = [e for e in logs if e["log_level"] == "warning"]
    assert len(warnings) == 1
    assert warnings[0]["dropped_count"] == 2
    assert warnings[0]["request_id"] == "req-1"
    assert "text" not in str(warnings[0])
    assert "1002" not in str(warnings[0])


async def test_no_missing_chunk_means_no_retry_and_no_warning() -> None:
    rig = Rig([_chunk(1)])

    with capture_logs() as logs:
        await _retrieve(rig, ["alpha"])

    assert rig.retrieval.calls == 1
    assert [e for e in logs if e["log_level"] == "warning"] == []


@pytest.mark.parametrize("keys", [["alpha", "beta"], ["beta", "alpha"], ["beta", "alpha", "beta"]])
async def test_collection_key_follows_the_chunk_collection_not_key_order(
    keys: list[str],
) -> None:
    rig = Rig([_chunk(1, ALPHA), _chunk(2, BETA)])

    result = await _retrieve(rig, keys)

    assert {c.ordinal: c.collection_key for c in result.chunks} == {1: "alpha", 2: "beta"}


def test_invalid_retrieval_request_is_a_generic_request_validation_error() -> None:
    error = InvalidRetrievalRequest("scope_too_large", data={"total_tokens": 5})

    assert isinstance(error, InvalidRequestError)
    assert isinstance(error, InvalidInputError)
    assert error.code == "validation_error"
    assert error.data == {"reason": "scope_too_large", "total_tokens": 5}
    assert InvalidRequestError("x").data == {"reason": "x"}
