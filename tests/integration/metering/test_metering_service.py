"""Metering recorder and repo against real Postgres, as the non-owner app role."""

import uuid
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.exc import ProgrammingError
from structlog.testing import capture_logs

from qumind.core.config import ModelRole, ModelRoleSettings
from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.metering.errors import InvalidUsageSource
from qumind.core.metering.models import UsageSource
from qumind.core.metering.repo import UsageRepo
from qumind.core.metering.schemas import IndexingUsage, JobUsage, RequestUsage
from qumind.core.metering.service import MeteringService
from qumind.core.usage_types import AttemptOutcome, ModelCallUsage, ModelOperation
from tests.integration.seeding import (
    owner_engine,
    seed_client_app,
    seed_job,
    seed_namespace,
    set_namespace_status,
)
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration

MODELS = {
    ModelRole.GENERATOR: ModelRoleSettings.model_validate(
        {
            "base_url": "http://g.local/v1",
            "model": "gen",
            "input_cost_micros_per_1m_tokens": 1_000_000,
            "output_cost_micros_per_1m_tokens": 2_000_000,
        }
    ),
    ModelRole.EMBEDDER: ModelRoleSettings.model_validate(
        {
            "base_url": "http://e.local/v1",
            "model": "emb",
            "input_cost_micros_per_1m_tokens": 0,
            "output_cost_micros_per_1m_tokens": 0,
        }
    ),
}


def _usage(
    role: ModelRole = ModelRole.GENERATOR,
    *,
    input_tokens: int = 1000,
    output_tokens: int = 500,
    outcome: AttemptOutcome = AttemptOutcome.SUCCEEDED,
    estimated: int | None = None,
) -> ModelCallUsage:
    server = outcome is AttemptOutcome.SUCCEEDED
    return ModelCallUsage(
        call_id=uuid.uuid4(),
        role=role,
        model="gen" if role is ModelRole.GENERATOR else "emb",
        operation=ModelOperation.CHAT,
        attempt=1,
        outcome=outcome,
        input_tokens=input_tokens if server else 0,
        output_tokens=output_tokens if server else 0,
        duration_ms=10,
        status_code=200 if server else None,
        has_server_usage=server,
        estimated_input_tokens=estimated,
    )


@pytest.fixture
async def world(migrated_db: DbUrls) -> dict[str, uuid.UUID]:
    async with owner_engine(migrated_db) as eng:
        app = await seed_client_app(eng, "a")
        ns_a = await seed_namespace(eng, app, "a")
        return {
            "app": app,
            "ns_a": ns_a,
            "ns_b": await seed_namespace(eng, app, "b"),
            "job_a": await seed_job(eng, app, ns_a),
            "job_a2": await seed_job(eng, app, ns_a),
        }


@pytest.fixture
def service(app_db: Database) -> MeteringService:
    return MeteringService(app_db, MODELS, "USD")


async def _summary(
    app_db: Database, service: MeteringService, ns: uuid.UUID, job: uuid.UUID
) -> Any:
    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        return await service.summarize_job(session, ns, job)


async def test_job_usage_row_is_written_with_cost_and_source(
    app_db: Database, service: MeteringService, world: dict[str, uuid.UUID]
) -> None:
    ns, job = world["ns_a"], world["job_a"]

    await service.recorder_for(JobUsage(ns, job, 2)).record(_usage())

    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        row = (await session.execute(text("SELECT * FROM usage_event"))).mappings().one()
    assert (row["source"], row["job_id"], row["job_attempt"]) == ("job", job, 2)
    assert row["document_id"] is None
    assert row["cost_micros"] == 2000  # 1000*1 + 500*2 micros per 1M tokens
    assert row["currency"] == "USD"
    assert row["outcome"] == "succeeded"


async def test_indexing_usage_records_source_document_key_and_collection_key(
    app_db: Database, service: MeteringService, world: dict[str, uuid.UUID]
) -> None:
    ns, doc = world["ns_a"], uuid.uuid4()

    await service.recorder_for(IndexingUsage(ns, doc, "intro.md", "handbook")).record(
        _usage(ModelRole.EMBEDDER)
    )

    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        row = (await session.execute(text("SELECT * FROM usage_event"))).mappings().one()
    assert row["source"] == "indexing"
    assert (row["document_id"], row["document_key"], row["collection_key"]) == (
        doc,
        "intro.md",
        "handbook",
    )
    assert row["job_id"] is None
    assert row["cost_micros"] == 0


async def test_summarize_job_totals_by_role(
    app_db: Database, service: MeteringService, world: dict[str, uuid.UUID]
) -> None:
    ns, job = world["ns_a"], world["job_a"]
    rec = service.recorder_for(JobUsage(ns, job, 1))
    await rec.record(_usage(input_tokens=2_000_000_000, output_tokens=0))
    await rec.record(_usage(input_tokens=2_000_000_000, output_tokens=0))  # sum > int4
    await rec.record(_usage(outcome=AttemptOutcome.TIMEOUT, estimated=300))
    await rec.record(_usage(ModelRole.EMBEDDER, input_tokens=70, output_tokens=0))
    await service.recorder_for(JobUsage(ns, world["job_a2"], 1)).record(_usage())  # other job

    summary = await _summary(app_db, service, ns, job)

    by_role = {r.role: r for r in summary.by_role}
    gen = by_role["generator"]
    assert gen.attempts == 3
    assert gen.input_tokens == 4_000_000_000
    assert type(gen.input_tokens) is int
    assert gen.estimated_input_tokens == 300
    assert gen.cost_micros == 4_000_000_000
    assert gen.outcome_counts == {AttemptOutcome.SUCCEEDED: 2, AttemptOutcome.TIMEOUT: 1}
    assert by_role["embedder"].input_tokens == 70
    assert summary.attempts == 4
    assert summary.input_tokens == 4_000_000_070
    assert summary.cost_micros_by_currency == {"USD": 4_000_000_000}


async def test_summarize_job_breaks_usage_down_per_job_attempt(
    app_db: Database, service: MeteringService, world: dict[str, uuid.UUID]
) -> None:
    ns, job = world["ns_a"], world["job_a"]
    await service.recorder_for(JobUsage(ns, job, 1)).record(
        _usage(outcome=AttemptOutcome.TIMEOUT, estimated=40)
    )
    await service.recorder_for(JobUsage(ns, job, 2)).record(_usage())
    await service.recorder_for(JobUsage(ns, job, 2)).record(_usage(ModelRole.EMBEDDER))
    await service.recorder_for(JobUsage(ns, world["job_a2"], 1)).record(_usage())  # other job

    summary = await _summary(app_db, service, ns, job)

    first, second = summary.by_attempt
    assert (first.job_attempt, first.model_calls) == (1, 1)
    assert (first.input_tokens, first.estimated_input_tokens) == (0, 40)
    assert (second.job_attempt, second.model_calls) == (2, 2)
    assert second.input_tokens == 2000
    assert second.cost_micros_by_currency == {"USD": 2000}


async def test_summarize_job_by_attempt_cannot_see_other_namespaces(
    app_db: Database, service: MeteringService, world: dict[str, uuid.UUID]
) -> None:
    await service.recorder_for(JobUsage(world["ns_a"], world["job_a"], 1)).record(_usage())

    summary = await _summary(app_db, service, world["ns_b"], world["job_a"])

    assert summary.by_attempt == ()


async def test_summarize_job_without_events_is_empty(
    app_db: Database, service: MeteringService, world: dict[str, uuid.UUID]
) -> None:
    summary = await _summary(app_db, service, world["ns_a"], uuid.uuid4())

    assert summary.by_role == ()
    assert summary.attempts == 0


async def test_usage_persists_when_callers_transaction_rolls_back(
    app_db: Database, service: MeteringService, world: dict[str, uuid.UUID]
) -> None:
    ns, job = world["ns_a"], world["job_a"]
    rec = service.recorder_for(JobUsage(ns, job, 1))

    async def failing_step() -> None:
        async with app_db.unit_of_work(RlsContext(namespace_id=ns)):
            await rec.record(_usage(outcome=AttemptOutcome.SERVER_ERROR))
            msg = "step failed"
            raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="step failed"):
        await failing_step()

    summary = await _summary(app_db, service, ns, job)
    assert summary.attempts == 1


async def test_purging_namespace_drops_usage_with_warning_and_does_not_raise(
    app_db: Database,
    service: MeteringService,
    world: dict[str, uuid.UUID],
    migrated_db: DbUrls,
) -> None:
    ns, job = world["ns_a"], world["job_a"]
    async with owner_engine(migrated_db) as eng:
        await set_namespace_status(eng, world["app"], ns, "purging")

    with capture_logs() as logs:
        await service.recorder_for(JobUsage(ns, job, 1)).record(_usage())

    assert any(e["event"] == "usage_dropped_namespace_purging" for e in logs)
    assert (await _summary(app_db, service, ns, job)).attempts == 0


async def test_summary_cannot_read_other_namespaces_usage(
    app_db: Database, service: MeteringService, world: dict[str, uuid.UUID]
) -> None:
    job = world["job_a"]
    await service.recorder_for(JobUsage(world["ns_a"], job, 1)).record(_usage())

    # Repo filter alone (RLS context deliberately set to the owning namespace).
    async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_a"])) as session:
        via_repo = await UsageRepo().summarize_job(session, world["ns_b"], job)
    # RLS alone: no namespace_id filter, ns_b's context must still see no ns_a rows.
    async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_b"])) as session:
        raw = (await session.execute(text("SELECT namespace_id FROM usage_event"))).all()

    assert via_repo.by_role == ()
    assert raw == []


async def test_recorder_rejects_row_for_other_namespace_source(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    source = JobUsage(world["ns_b"], uuid.uuid4(), 1)
    async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_a"])) as session:
        with pytest.raises(InvalidUsageSource):
            await UsageRepo().insert(
                session, world["ns_a"], source, _usage(), cost_micros=0, currency="USD"
            )


def test_repo_exposes_no_update_or_delete() -> None:
    public = {n for n in dir(UsageRepo) if not n.startswith("_")}

    assert public == {"insert", "summarize_job"}


async def test_app_role_update_and_delete_on_usage_fail(
    app_db: Database, service: MeteringService, world: dict[str, uuid.UUID]
) -> None:
    ns = world["ns_a"]
    await service.recorder_for(JobUsage(ns, world["job_a"], 1)).record(_usage())

    for sql in ("UPDATE usage_event SET cost_micros = 0", "DELETE FROM usage_event"):
        with pytest.raises(ProgrammingError):
            async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
                await session.execute(text(sql))


async def test_recorder_for_request_records_event(
    app_db: Database, service: MeteringService, world: dict[str, uuid.UUID]
) -> None:
    ns, req_id = world["ns_a"], uuid.uuid4()

    await service.recorder_for(RequestUsage(ns, req_id)).record(_usage())

    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        row = (await session.execute(text("SELECT * FROM usage_event"))).mappings().one()
    assert row["source"] == UsageSource.REQUEST
    assert row["request_id"] == req_id
    assert row["job_id"] is None
    assert row["job_attempt"] is None
    assert row["document_id"] is None
    assert row["document_key"] is None
    assert row["collection_key"] is None
    assert row["role"] == "generator"
    assert row["model"] == "gen"
    assert row["input_tokens"] == 1000
    assert row["output_tokens"] == 500
    assert row["duration_ms"] == 10
    assert row["cost_micros"] == 2000  # 1000*1 + 500*2 micros per 1M tokens
    assert row["currency"] == "USD"
    assert row["outcome"] == "succeeded"
    assert row["has_server_usage"] is True
    assert row["estimated_input_tokens"] is None


async def test_request_usage_records_failed_attempt_with_estimate(
    app_db: Database, service: MeteringService, world: dict[str, uuid.UUID]
) -> None:
    ns, req_id = world["ns_a"], uuid.uuid4()

    await service.recorder_for(RequestUsage(ns, req_id)).record(
        _usage(outcome=AttemptOutcome.TIMEOUT, estimated=250)
    )

    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        row = (await session.execute(text("SELECT * FROM usage_event"))).mappings().one()
    assert row["source"] == UsageSource.REQUEST
    assert row["request_id"] == req_id
    assert row["outcome"] == "timeout"
    assert row["has_server_usage"] is False
    assert row["input_tokens"] == 0
    assert row["output_tokens"] == 0
    assert row["estimated_input_tokens"] == 250
    assert row["cost_micros"] == 0


async def test_recorder_rejects_request_source_for_other_namespace(
    app_db: Database, world: dict[str, uuid.UUID]
) -> None:
    source = RequestUsage(world["ns_b"], uuid.uuid4())
    async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_a"])) as session:
        with pytest.raises(InvalidUsageSource):
            await UsageRepo().insert(
                session, world["ns_a"], source, _usage(), cost_micros=0, currency="USD"
            )


async def test_request_usage_does_not_leak_into_summarize_job_or_other_namespace(
    app_db: Database, service: MeteringService, world: dict[str, uuid.UUID]
) -> None:
    ns_a, ns_b, job_a = world["ns_a"], world["ns_b"], world["job_a"]
    req_id = uuid.uuid4()

    await service.recorder_for(JobUsage(ns_a, job_a, 1)).record(_usage())
    await service.recorder_for(RequestUsage(ns_a, req_id)).record(_usage(input_tokens=5000))

    summary_job = await _summary(app_db, service, ns_a, job_a)
    summary_req_as_job = await _summary(app_db, service, ns_a, req_id)
    async with app_db.unit_of_work(RlsContext(namespace_id=ns_b)) as session:
        seen_by_other_ns = (await session.execute(text("SELECT request_id FROM usage_event"))).all()

    assert summary_job.attempts == 1
    assert summary_job.input_tokens == 1000
    assert summary_req_as_job.attempts == 0
    assert summary_req_as_job.by_role == ()
    assert seen_by_other_ns == []


async def test_purging_namespace_drops_request_usage_with_warning_and_does_not_raise(
    app_db: Database,
    service: MeteringService,
    world: dict[str, uuid.UUID],
    migrated_db: DbUrls,
) -> None:
    ns, req_id = world["ns_a"], uuid.uuid4()
    async with owner_engine(migrated_db) as eng:
        await set_namespace_status(eng, world["app"], ns, "purging")

    with capture_logs() as logs:
        await service.recorder_for(RequestUsage(ns, req_id)).record(_usage())

    assert any(e["event"] == "usage_dropped_namespace_purging" for e in logs)
    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        count = (await session.execute(text("SELECT count(*) FROM usage_event"))).scalar_one()
    assert count == 0
