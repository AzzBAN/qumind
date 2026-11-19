"""``JobService`` over in-memory fakes (A6 idempotency, A7 prevalidate, D17 fence, transitions)."""

import uuid
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel, ConfigDict
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.db.rls import RlsContext
from qumind.core.jobs.errors import (
    IdempotencyKeyConflict,
    InvalidJobInput,
    InvalidJobTransition,
    JobLeaseLost,
    JobNotFound,
    UnknownPipeline,
)
from qumind.core.jobs.models import Job, JobStatus
from qumind.core.jobs.pipeline import PipelineContext, PipelineRegistration
from qumind.core.jobs.registry import PipelineRegistry
from qumind.core.jobs.service import JobService
from qumind.core.tenancy.errors import NamespaceFrozen, NamespaceNotFound, NamespacePurging
from qumind.core.tenancy.models import NamespaceStatus
from qumind.core.tenancy.schemas import NamespaceRead
from tests.fakes.echo_pipeline import ECHO_PIPELINE


class FakeDb:
    def __init__(self, events: list[str]) -> None:
        self._events = events
        self.contexts: list[RlsContext] = []

    @asynccontextmanager
    async def unit_of_work(self, context: RlsContext) -> AsyncIterator[AsyncSession]:
        self.contexts.append(context)
        self._events.append("begin")
        yield cast(AsyncSession, MagicMock())
        self._events.append("commit")


class FakeJobStore:
    """Mimics ``JobRepo``: key unique per client app, reads scoped to one namespace."""

    def __init__(self) -> None:
        self.rows: dict[uuid.UUID, Job] = {}

    async def insert_if_absent(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        client_app_id: uuid.UUID,
        *,
        pipeline: str,
        idempotency_key: str,
        request_fingerprint: str,
        job_input: Mapping[str, Any],
    ) -> Job | None:
        if any(
            j.client_app_id == client_app_id and j.idempotency_key == idempotency_key
            for j in self.rows.values()
        ):
            return None
        now = datetime.now(UTC)
        job = Job(
            id=uuid.uuid4(),
            namespace_id=namespace_id,
            client_app_id=client_app_id,
            pipeline=pipeline,
            idempotency_key=idempotency_key,
            request_fingerprint=request_fingerprint,
            status="queued",
            input=dict(job_input),
            attempts=0,
            created_at=now,
            updated_at=now,
        )
        self.rows[job.id] = job
        return job

    async def get_by_id(
        self, session: AsyncSession, namespace_id: uuid.UUID, job_id: uuid.UUID
    ) -> Job | None:
        job = self.rows.get(job_id)
        return job if job is not None and job.namespace_id == namespace_id else None

    async def get_by_idempotency_key(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        client_app_id: uuid.UUID,
        idempotency_key: str,
    ) -> Job | None:
        for job in self.rows.values():
            if (job.namespace_id, job.client_app_id, job.idempotency_key) == (
                namespace_id,
                client_app_id,
                idempotency_key,
            ):
                return job
        return None

    async def transition(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        job_id: uuid.UUID,
        *,
        from_statuses: Any,
        to_status: JobStatus,
        attempts_increment: int = 0,
        output: Mapping[str, Any] | None = None,
        error: Mapping[str, Any] | None = None,
        started_at: datetime | None = None,
        finished_at: datetime | None = None,
        clear_run_state: bool = False,
        expected_attempts: int | None = None,
    ) -> Job | None:
        job = await self.get_by_id(session, namespace_id, job_id)
        if job is None or job.status not in {s.value for s in from_statuses}:
            return None
        if expected_attempts is not None and job.attempts != expected_attempts:
            return None
        job.status = to_status.value
        job.attempts += attempts_increment
        if clear_run_state:
            job.output = job.error = job.started_at = job.finished_at = None
        job.output = dict(output) if output is not None else job.output
        job.error = dict(error) if error is not None else job.error
        job.started_at = started_at or job.started_at
        job.finished_at = finished_at or job.finished_at
        return job


class Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    count: int


class Out(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Harness:
    def __init__(self) -> None:
        self.events: list[str] = []
        self.db = FakeDb(self.events)
        self.store = FakeJobStore()
        self.purging: set[uuid.UUID] = set()
        self.prevalidated: list[Strict] = []
        self.prevalidate_error: Exception | None = None

        async def fence(session: AsyncSession, namespace_id: uuid.UUID) -> None:
            self.events.append("fence")
            if namespace_id in self.purging:
                raise NamespacePurging

        async def cancel_lock(session: AsyncSession, namespace_id: uuid.UUID) -> None:
            self.events.append("cancel_lock")

        async def run(ctx: PipelineContext, job_input: Strict) -> Out:
            return Out()

        async def prevalidate(ctx: PipelineContext, job_input: Strict) -> None:
            self.events.append("prevalidate")
            self.prevalidated.append(job_input)
            if self.prevalidate_error is not None:
                raise self.prevalidate_error

        self.registry = PipelineRegistry()
        self.registry.register(ECHO_PIPELINE)
        self.registry.register(
            PipelineRegistration(
                name="strict",
                input_schema=Strict,
                output_schema=Out,
                run=run,
                prevalidate=prevalidate,
            )
        )
        self.service = JobService(
            self.db,
            self.registry,
            context_factory=lambda namespace_id: cast(PipelineContext, MagicMock()),
            repo=self.store,
            fence=fence,
            cancel_lock=cancel_lock,
        )


@pytest.fixture
def h() -> Harness:
    return Harness()


def _ns(
    status: NamespaceStatus = NamespaceStatus.ACTIVE,
    client_app_id: uuid.UUID | None = None,
) -> NamespaceRead:
    return NamespaceRead(
        id=uuid.uuid4(),
        client_app_id=client_app_id or uuid.uuid4(),
        external_key="k",
        status=status,
        frozen_at=None,
        created_at=datetime.now(UTC),
    )


async def _submit(h: Harness, ns: NamespaceRead, key: str = "k1", count: object = 1) -> Any:
    return await h.service.submit(
        ns, pipeline="strict", idempotency_key=key, job_input={"count": count}
    )


async def test_submit_creates_queued_job_inside_the_write_fence(h: Harness) -> None:
    ns = _ns()

    result = await _submit(h, ns)

    assert (result.is_duplicate, result.job.status, result.job.attempts) == (
        False,
        JobStatus.QUEUED,
        0,
    )
    assert result.job.input == {"count": 1}
    write_tx = h.events[h.events.index("fence") - 1 : h.events.index("fence") + 1]
    assert write_tx == ["begin", "fence"]


async def test_same_idempotency_key_returns_same_job(h: Harness) -> None:
    ns = _ns()
    first = await _submit(h, ns)

    second = await _submit(h, ns)

    assert second.job.id == first.job.id
    assert (first.is_duplicate, second.is_duplicate) == (False, True)
    assert len(h.store.rows) == 1
    assert len(h.prevalidated) == 1  # a true retry is not re-validated


async def test_same_key_other_namespace_conflicts(h: Harness) -> None:
    ns_a = _ns()
    ns_b = _ns(client_app_id=ns_a.client_app_id)
    await _submit(h, ns_a)

    with pytest.raises(IdempotencyKeyConflict) as exc:
        await _submit(h, ns_b)

    assert exc.value.code == "idempotency_key_conflict"
    assert len(h.store.rows) == 1


async def test_same_key_in_another_client_app_is_independent(h: Harness) -> None:
    await _submit(h, _ns())

    result = await _submit(h, _ns())

    assert result.is_duplicate is False
    assert len(h.store.rows) == 2


async def test_same_key_different_body_conflicts(h: Harness) -> None:
    ns = _ns()
    await _submit(h, ns, count=1)

    with pytest.raises(IdempotencyKeyConflict):
        await _submit(h, ns, count=2)

    assert len(h.store.rows) == 1


async def test_same_key_different_pipeline_conflicts(h: Harness) -> None:
    ns = _ns()
    await _submit(h, ns)

    with pytest.raises(IdempotencyKeyConflict):
        await h.service.submit(
            ns,
            pipeline="echo",
            idempotency_key="k1",
            job_input={"collection_ids": [str(uuid.uuid4())], "embedding_model": "m"},
        )


async def test_frozen_namespace_rejects_new_jobs(h: Harness) -> None:
    with pytest.raises(NamespaceFrozen) as exc:
        await _submit(h, _ns(NamespaceStatus.FROZEN))

    assert exc.value.code == "namespace_frozen"
    assert h.store.rows == {}
    assert h.events == []


async def test_purging_namespace_looks_missing_on_submit(h: Harness) -> None:
    with pytest.raises(NamespaceNotFound):
        await _submit(h, _ns(NamespaceStatus.PURGING))


async def test_unknown_pipeline_rejected(h: Harness) -> None:
    with pytest.raises(UnknownPipeline):
        await h.service.submit(_ns(), pipeline="nope", idempotency_key="k", job_input={})


async def test_schema_violation_is_invalid_job_input_without_echoing_values(h: Harness) -> None:
    with pytest.raises(InvalidJobInput) as exc:
        await _submit(h, _ns(), count="secret-not-an-int")

    assert exc.value.code == "invalid_job_input"
    assert exc.value.data["reason"] == "input_schema_invalid"
    assert "secret-not-an-int" not in repr(exc.value.data)
    assert h.store.rows == {}


async def test_prevalidate_failure_rejects_submission(h: Harness) -> None:
    h.prevalidate_error = InvalidJobInput("unknown collection")

    with pytest.raises(InvalidJobInput):
        await _submit(h, _ns())

    assert h.store.rows == {}


async def test_prevalidate_runs_before_the_write_transaction(h: Harness) -> None:
    await _submit(h, _ns())

    assert h.events.index("prevalidate") < h.events.index("fence")
    assert h.prevalidated == [Strict(count=1)]


async def test_submit_write_rejected_when_namespace_purging_after_resolution(h: Harness) -> None:
    ns = _ns()
    h.purging.add(ns.id)

    with pytest.raises(NamespacePurging):
        await _submit(h, ns)

    assert h.store.rows == {}


async def _queued(h: Harness, ns: NamespaceRead) -> uuid.UUID:
    return (await _submit(h, ns)).job.id


async def test_job_lifecycle_tracks_attempts_and_timestamps(h: Harness) -> None:
    ns = _ns()
    job_id = await _queued(h, ns)

    running = await h.service.start_attempt(ns.id, job_id, expected_attempts=0)
    retried = await h.service.requeue(ns.id, job_id, expected_attempts=1)
    running_again = await h.service.start_attempt(ns.id, job_id, expected_attempts=1)
    done = await h.service.succeed(ns.id, job_id, {"ok": True}, expected_attempts=2)

    assert (running.status, running.attempts) == (JobStatus.RUNNING, 1)
    assert retried.status is JobStatus.QUEUED
    assert (retried.started_at, retried.output) == (None, None)
    assert running_again.attempts == 2
    assert (done.status, done.output) == (JobStatus.SUCCEEDED, {"ok": True})
    assert done.started_at is not None
    assert done.finished_at is not None


async def test_fail_records_error(h: Harness) -> None:
    ns = _ns()
    job_id = await _queued(h, ns)
    await h.service.start_attempt(ns.id, job_id, expected_attempts=0)

    failed = await h.service.fail(ns.id, job_id, {"code": "model_unavailable"}, expected_attempts=1)

    assert (failed.status, failed.error) == (JobStatus.FAILED, {"code": "model_unavailable"})


@pytest.mark.parametrize(
    "operation",
    ["succeed", "fail", "requeue"],
)
async def test_invalid_transition_rejected(h: Harness, operation: str) -> None:
    ns = _ns()
    job_id = await _queued(h, ns)  # still queued: cannot succeed, fail-with-run, or requeue
    call = {
        "succeed": lambda: h.service.succeed(ns.id, job_id, {}, expected_attempts=0),
        "fail": lambda: h.service.fail(ns.id, job_id, {}, expected_attempts=0),
        "requeue": lambda: h.service.requeue(ns.id, job_id, expected_attempts=0),
    }[operation]

    if operation == "fail":
        # queued -> failed is allowed (a job that cannot start); use a terminal job instead
        await h.service.cancel(ns.id, job_id)
        with pytest.raises(InvalidJobTransition):
            await call()
        return
    with pytest.raises(InvalidJobTransition) as exc:
        await call()
    assert exc.value.code == "invalid_job_transition"


async def test_terminal_job_cannot_start_again(h: Harness) -> None:
    ns = _ns()
    job_id = await _queued(h, ns)
    await h.service.start_attempt(ns.id, job_id, expected_attempts=0)
    await h.service.succeed(ns.id, job_id, {}, expected_attempts=1)

    with pytest.raises(InvalidJobTransition):
        await h.service.start_attempt(ns.id, job_id, expected_attempts=1)
    with pytest.raises(InvalidJobTransition):
        await h.service.cancel(ns.id, job_id)


async def test_job_write_rejected_when_namespace_purging(h: Harness) -> None:
    ns = _ns()
    job_id = await _queued(h, ns)
    h.purging.add(ns.id)

    with pytest.raises(NamespacePurging):
        await h.service.start_attempt(ns.id, job_id, expected_attempts=0)

    assert h.store.rows[job_id].status == "queued"


async def test_cancel_allowed_when_namespace_purging(h: Harness) -> None:
    ns = _ns()
    job_id = await _queued(h, ns)
    await h.service.start_attempt(ns.id, job_id, expected_attempts=0)
    h.purging.add(ns.id)
    h.events.clear()

    cancelled = await h.service.cancel(ns.id, job_id)

    assert cancelled.status is JobStatus.CANCELLED
    assert cancelled.finished_at is not None
    assert "fence" not in h.events
    assert "cancel_lock" in h.events


async def test_cancel_queued_job_and_repeat_is_a_no_op(h: Harness) -> None:
    ns = _ns()
    job_id = await _queued(h, ns)

    first = await h.service.cancel(ns.id, job_id)
    again = await h.service.cancel(ns.id, job_id)

    assert first.status is again.status is JobStatus.CANCELLED


async def test_get_other_namespace_job_is_not_found(h: Harness) -> None:
    ns = _ns()
    job_id = await _queued(h, ns)

    with pytest.raises(JobNotFound):
        await h.service.get(uuid.uuid4(), job_id)
    with pytest.raises(JobNotFound):
        await h.service.start_attempt(uuid.uuid4(), job_id, expected_attempts=0)
    with pytest.raises(JobNotFound):
        await h.service.cancel(uuid.uuid4(), job_id)

    assert (await h.service.get(ns.id, job_id)).id == job_id


@pytest.mark.parametrize("operation", ["start_attempt", "requeue", "succeed", "fail"])
async def test_write_from_an_old_attempt_is_refused_as_lease_lost(
    h: Harness, operation: str
) -> None:
    ns = _ns()
    job_id = await _queued(h, ns)
    await h.service.start_attempt(ns.id, job_id, expected_attempts=0)  # attempt 1
    await h.service.requeue(ns.id, job_id, expected_attempts=1)
    await h.service.start_attempt(ns.id, job_id, expected_attempts=1)  # attempt 2 took over
    calls = {
        "start_attempt": lambda: h.service.start_attempt(ns.id, job_id, expected_attempts=0),
        "requeue": lambda: h.service.requeue(ns.id, job_id, expected_attempts=1),
        "succeed": lambda: h.service.succeed(ns.id, job_id, {"x": 1}, expected_attempts=1),
        "fail": lambda: h.service.fail(ns.id, job_id, {"code": "x"}, expected_attempts=1),
    }

    with pytest.raises(JobLeaseLost) as lost:
        await calls[operation]()

    assert lost.value.code == "job_lease_lost"
    row = await h.service.get(ns.id, job_id)
    assert (row.status, row.attempts, row.output, row.error) == (JobStatus.RUNNING, 2, None, None)
