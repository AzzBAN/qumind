"""Unit tests for ``RequestUsage`` source mapping, validation, and metering."""

import dataclasses
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from structlog.testing import capture_logs

from qumind.core.config import ModelRole, ModelRoleSettings
from qumind.core.db.rls import RlsContext
from qumind.core.metering import service as metering_service
from qumind.core.metering.errors import InvalidUsageSource
from qumind.core.metering.models import UsageEvent, UsageSource
from qumind.core.metering.repo import UsageRepo, _source_columns
from qumind.core.metering.schemas import JobUsageSummary, RequestUsage, UsageSourceRef
from qumind.core.metering.service import MeteringService
from qumind.core.tenancy.errors import NamespacePurging
from qumind.core.usage_types import AttemptOutcome, ModelCallUsage, ModelOperation

MODELS: dict[ModelRole, ModelRoleSettings] = {
    ModelRole.EMBEDDER: ModelRoleSettings.model_validate(
        {
            "base_url": "http://e.local/v1",
            "model": "emb-model",
            "input_cost_micros_per_1m_tokens": 500_000,
            "output_cost_micros_per_1m_tokens": 0,
        }
    ),
}


def _usage(
    *,
    input_tokens: int = 2000,
    output_tokens: int = 0,
    duration_ms: int = 18,
    outcome: AttemptOutcome = AttemptOutcome.SUCCEEDED,
    estimated_input_tokens: int | None = None,
) -> ModelCallUsage:
    has_server_usage = outcome is AttemptOutcome.SUCCEEDED
    return ModelCallUsage(
        call_id=uuid.uuid4(),
        role=ModelRole.EMBEDDER,
        model="emb-model",
        operation=ModelOperation.EMBED,
        attempt=1,
        outcome=outcome,
        input_tokens=input_tokens if has_server_usage else 0,
        output_tokens=output_tokens if has_server_usage else 0,
        duration_ms=duration_ms,
        status_code=200 if has_server_usage else None,
        has_server_usage=has_server_usage,
        estimated_input_tokens=estimated_input_tokens,
    )


class _FakeSession:
    def __init__(self) -> None:
        self.added: list[Any] = []
        self.flushed: int = 0

    def add(self, obj: Any) -> None:
        self.added.append(obj)

    async def flush(self) -> None:
        self.flushed += 1


class _FakeDb:
    def __init__(self, session: _FakeSession) -> None:
        self.session = session
        self.contexts: list[RlsContext] = []

    @asynccontextmanager
    async def unit_of_work(self, context: RlsContext) -> AsyncIterator[Any]:
        self.contexts.append(context)
        yield self.session


class _RecordingStore:
    def __init__(self) -> None:
        self.inserts: list[dict[str, Any]] = []

    async def insert(
        self,
        session: Any,
        namespace_id: uuid.UUID,
        source: UsageSourceRef,
        usage: ModelCallUsage,
        *,
        cost_micros: int,
        currency: str,
    ) -> None:
        self.inserts.append(
            {
                "session": session,
                "namespace_id": namespace_id,
                "source": source,
                "usage": usage,
                "cost_micros": cost_micros,
                "currency": currency,
            }
        )

    async def summarize_job(
        self, session: Any, namespace_id: uuid.UUID, job_id: uuid.UUID
    ) -> JobUsageSummary:
        return JobUsageSummary(job_id=job_id, by_role=())


def test_request_usage_is_frozen_with_slots() -> None:
    ns, req = uuid.uuid4(), uuid.uuid4()
    source = RequestUsage(namespace_id=ns, request_id=req)

    assert source.namespace_id == ns
    assert source.request_id == req
    assert not hasattr(source, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        source.request_id = uuid.uuid4()  # type: ignore[misc]


def test_source_columns_maps_request_usage() -> None:
    ns, req = uuid.uuid4(), uuid.uuid4()

    cols = _source_columns(RequestUsage(namespace_id=ns, request_id=req))

    assert cols == {"source": UsageSource.REQUEST, "request_id": req}


async def test_usage_repo_insert_builds_request_usage_event() -> None:
    ns, req = uuid.uuid4(), uuid.uuid4()
    session = _FakeSession()
    usage = _usage(input_tokens=4000, duration_ms=25)

    await UsageRepo().insert(
        session,  # type: ignore[arg-type]
        ns,
        RequestUsage(namespace_id=ns, request_id=req),
        usage,
        cost_micros=2000,
        currency="USD",
    )

    assert session.flushed == 1
    assert len(session.added) == 1
    event = session.added[0]
    assert isinstance(event, UsageEvent)
    assert event.namespace_id == ns
    assert event.source is UsageSource.REQUEST
    assert event.request_id == req
    assert event.job_id is None
    assert event.job_attempt is None
    assert event.document_id is None
    assert event.document_key is None
    assert event.collection_key is None
    assert event.role == "embedder"
    assert event.model == "emb-model"
    assert event.input_tokens == 4000
    assert event.output_tokens == 0
    assert event.duration_ms == 25
    assert event.cost_micros == 2000
    assert event.currency == "USD"
    assert event.outcome is AttemptOutcome.SUCCEEDED
    assert event.has_server_usage is True
    assert event.estimated_input_tokens is None


async def test_usage_repo_insert_rejects_request_usage_for_other_namespace() -> None:
    ns_a, ns_b, req = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    session = _FakeSession()

    with pytest.raises(InvalidUsageSource):
        await UsageRepo().insert(
            session,  # type: ignore[arg-type]
            ns_a,
            RequestUsage(namespace_id=ns_b, request_id=req),
            _usage(),
            cost_micros=0,
            currency="USD",
        )

    assert session.added == []
    assert session.flushed == 0


async def test_recorder_for_request_records_event(monkeypatch: pytest.MonkeyPatch) -> None:
    ns, req = uuid.uuid4(), uuid.uuid4()
    fenced: list[uuid.UUID] = []

    async def _fake_fence(session: Any, namespace_id: uuid.UUID) -> None:
        fenced.append(namespace_id)

    monkeypatch.setattr(metering_service, "acquire_write_fence", _fake_fence)
    session = _FakeSession()
    db = _FakeDb(session)
    service = MeteringService(db, MODELS, "USD")
    usage = _usage(input_tokens=2000, duration_ms=14)

    await service.recorder_for(RequestUsage(namespace_id=ns, request_id=req)).record(usage)

    assert db.contexts == [RlsContext(namespace_id=ns)]
    assert fenced == [ns]
    assert session.flushed == 1
    event = session.added[0]
    assert isinstance(event, UsageEvent)
    assert event.source is UsageSource.REQUEST
    assert event.request_id == req
    assert event.cost_micros == 1000  # 2000 tokens * 500_000 micros / 1_000_000
    assert event.currency == "USD"
    assert event.job_id is None
    assert event.job_attempt is None
    assert event.document_id is None
    assert event.document_key is None
    assert event.collection_key is None


async def test_recorder_for_request_records_failed_attempt_with_estimate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ns, req = uuid.uuid4(), uuid.uuid4()

    async def _fake_fence(session: Any, namespace_id: uuid.UUID) -> None:
        return None

    monkeypatch.setattr(metering_service, "acquire_write_fence", _fake_fence)
    session = _FakeSession()
    service = MeteringService(_FakeDb(session), MODELS, "USD")
    usage = _usage(outcome=AttemptOutcome.TIMEOUT, estimated_input_tokens=320)

    await service.recorder_for(RequestUsage(namespace_id=ns, request_id=req)).record(usage)

    event = session.added[0]
    assert isinstance(event, UsageEvent)
    assert event.source is UsageSource.REQUEST
    assert event.request_id == req
    assert event.outcome is AttemptOutcome.TIMEOUT
    assert event.has_server_usage is False
    assert event.input_tokens == 0
    assert event.output_tokens == 0
    assert event.estimated_input_tokens == 320
    assert event.cost_micros == 0


async def test_recorder_for_request_drops_usage_when_namespace_purging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ns, req = uuid.uuid4(), uuid.uuid4()

    async def _purging_fence(session: Any, namespace_id: uuid.UUID) -> None:
        raise NamespacePurging

    monkeypatch.setattr(metering_service, "acquire_write_fence", _purging_fence)
    store = _RecordingStore()
    service = MeteringService(_FakeDb(_FakeSession()), MODELS, "USD", repo=store)

    with capture_logs() as logs:
        await service.recorder_for(RequestUsage(namespace_id=ns, request_id=req)).record(_usage())

    assert store.inserts == []
    assert any(
        e["event"] == "usage_dropped_namespace_purging" and e["namespace_id"] == str(ns)
        for e in logs
    )
