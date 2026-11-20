"""``SimilarityOperations``: namespace resolution, frozen check, and request metering (P2B-09)."""

import datetime as dt
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, cast

import pytest

from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.jobs.similarity import SimilarityOperations
from qumind.core.llm.usage import UsageRecorder
from qumind.core.metering.schemas import RequestUsage, UsageSourceRef
from qumind.core.similarity.schemas import SimilarityPair, SimilarityRequest, SimilarityResult
from qumind.core.tenancy.errors import NamespaceFrozen, NamespaceNotFound
from qumind.core.tenancy.models import NamespaceStatus
from qumind.core.tenancy.schemas import NamespaceRead
from qumind.core.usage_types import ModelCallUsage

CLIENT_APP_ID = uuid.UUID(int=9)
NAMESPACE_ID = uuid.UUID(int=1)


class FakeDatabase:
    def __init__(self) -> None:
        self.in_transaction = False
        self.contexts: list[RlsContext] = []

    @asynccontextmanager
    async def unit_of_work(self, context: RlsContext) -> AsyncIterator[object]:
        self.contexts.append(context)
        self.in_transaction = True
        try:
            yield object()
        finally:
            self.in_transaction = False


class FakeNamespaceLookup:
    def __init__(
        self,
        *,
        status: NamespaceStatus = NamespaceStatus.ACTIVE,
        error: Exception | None = None,
    ) -> None:
        self._status = status
        self._error = error

    async def get_by_external_key(
        self, session: object, client_app_id: uuid.UUID, key: str
    ) -> NamespaceRead:
        if self._error is not None:
            raise self._error
        return NamespaceRead(
            id=NAMESPACE_ID,
            client_app_id=client_app_id,
            external_key=key,
            status=self._status,
            created_at=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
        )


class StubRecorder:
    def __init__(self, source: UsageSourceRef) -> None:
        self.source = source

    async def record(self, usage: ModelCallUsage) -> None:
        pass


class FakeMetering:
    def __init__(self) -> None:
        self.sources: list[UsageSourceRef] = []

    def recorder_for(self, source: UsageSourceRef) -> UsageRecorder:
        self.sources.append(source)
        return StubRecorder(source)


class FakeSimilarityService:
    def __init__(self, db: FakeDatabase) -> None:
        self._db = db
        self.calls: list[tuple[SimilarityRequest, UsageRecorder]] = []
        self.saw_open_transaction: list[bool] = []
        self.error: Exception | None = None
        self.result = SimilarityResult(
            embedding_model="embedder-v1",
            pairs=(SimilarityPair(a=0, b=1, score=0.95),),
        )

    async def score_pairs(
        self, request: SimilarityRequest, *, recorder: UsageRecorder
    ) -> SimilarityResult:
        self.saw_open_transaction.append(self._db.in_transaction)
        self.calls.append((request, recorder))
        if self.error is not None:
            raise self.error
        return self.result


def _request() -> SimilarityRequest:
    return SimilarityRequest(texts=("alpha", "beta"), min_score=0.5)


async def test_score_pairs_resolves_namespace_and_runs_outside_db_transaction() -> None:
    db = FakeDatabase()
    similarity = FakeSimilarityService(db)
    metering = FakeMetering()
    ops = SimilarityOperations(
        cast(Database, db),
        similarity,
        metering,
        namespaces=cast(Any, FakeNamespaceLookup()),
    )
    req_id = uuid.uuid4()

    result = await ops.score_pairs(CLIENT_APP_ID, "ns", _request(), request_id=req_id)

    assert result == similarity.result
    assert db.contexts == [RlsContext(client_app_id=CLIENT_APP_ID)]
    assert similarity.saw_open_transaction == [False]
    assert metering.sources == [RequestUsage(namespace_id=NAMESPACE_ID, request_id=req_id)]


async def test_score_pairs_generates_request_id_when_omitted() -> None:
    db = FakeDatabase()
    similarity = FakeSimilarityService(db)
    metering = FakeMetering()
    ops = SimilarityOperations(
        cast(Database, db),
        similarity,
        metering,
        namespaces=cast(Any, FakeNamespaceLookup()),
    )

    await ops.score_pairs(CLIENT_APP_ID, "ns", _request())

    assert len(metering.sources) == 1
    source = metering.sources[0]
    assert isinstance(source, RequestUsage)
    assert source.namespace_id == NAMESPACE_ID
    assert isinstance(source.request_id, uuid.UUID)


async def test_score_pairs_rejects_frozen_namespace_before_scoring_or_metering() -> None:
    db = FakeDatabase()
    similarity = FakeSimilarityService(db)
    metering = FakeMetering()
    ops = SimilarityOperations(
        cast(Database, db),
        similarity,
        metering,
        namespaces=cast(Any, FakeNamespaceLookup(status=NamespaceStatus.FROZEN)),
    )

    with pytest.raises(NamespaceFrozen):
        await ops.score_pairs(CLIENT_APP_ID, "ns", _request())

    assert similarity.calls == []
    assert metering.sources == []


async def test_score_pairs_rejects_missing_namespace_before_scoring_or_metering() -> None:
    db = FakeDatabase()
    similarity = FakeSimilarityService(db)
    metering = FakeMetering()
    ops = SimilarityOperations(
        cast(Database, db),
        similarity,
        metering,
        namespaces=cast(Any, FakeNamespaceLookup(error=NamespaceNotFound())),
    )

    with pytest.raises(NamespaceNotFound):
        await ops.score_pairs(CLIENT_APP_ID, "ns", _request())

    assert similarity.calls == []
    assert metering.sources == []
