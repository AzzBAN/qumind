"""``JobRunner``: attempts, retries, lease, purge handling (spec §6.7, D17)."""

import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import pytest
from pydantic import BaseModel, ConfigDict

from qumind.core.config import DEFAULT_JOB_LEASE_GRACE_S, ModelRole
from qumind.core.jobs.errors import (
    ContentNotReady,
    InvalidJobTransition,
    JobCancelled,
    JobLeaseLost,
)
from qumind.core.jobs.models import JobStatus
from qumind.core.jobs.pipeline import PipelineContext, PipelineRegistration
from qumind.core.jobs.registry import PipelineRegistry
from qumind.core.jobs.runner import JobRunner, RunOutcome, error_payload
from qumind.core.jobs.schemas import JobRead
from qumind.core.jobs.tasks import RetryDelays, RetryTask
from qumind.core.llm.errors import ModelUnavailable
from qumind.core.tenancy.errors import NamespacePurging

NS = uuid.uuid4()
NOW = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
TIMEOUT_S = 60.0
LEASE_GRACE_S = DEFAULT_JOB_LEASE_GRACE_S
LEASE_S = TIMEOUT_S + LEASE_GRACE_S
MAX_ATTEMPTS = 3
DELAYS = RetryDelays(base_s=7.0, max_s=100.0, jitter=lambda _: 0.0)


class In(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    n: int = 1


class Out(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    doubled: int


class FakeLifecycle:
    def __init__(self, job: JobRead) -> None:
        self.job = job
        self.calls: list[str] = []
        self.cancel_if_succeed = False

    async def get(self, namespace_id: uuid.UUID, job_id: uuid.UUID) -> JobRead:
        return self.job

    def _set(self, **changes: Any) -> JobRead:
        self.job = self.job.model_copy(update=changes)
        return self.job

    def _fence(self, expected_attempts: int) -> None:
        """What ``JobRepo.transition`` does: refuse a write from an attempt that is not current."""
        if expected_attempts != self.job.attempts:
            raise JobLeaseLost

    async def start_attempt(
        self, namespace_id: uuid.UUID, job_id: uuid.UUID, *, expected_attempts: int
    ) -> JobRead:
        self._fence(expected_attempts)
        self.calls.append("start")
        return self._set(status=JobStatus.RUNNING, attempts=self.job.attempts + 1, started_at=NOW)

    async def requeue(
        self, namespace_id: uuid.UUID, job_id: uuid.UUID, *, expected_attempts: int
    ) -> JobRead:
        self._fence(expected_attempts)
        self.calls.append("requeue")
        return self._set(status=JobStatus.QUEUED, started_at=None)

    async def succeed(
        self, namespace_id: uuid.UUID, job_id: uuid.UUID, output: Any, *, expected_attempts: int
    ) -> JobRead:
        if self.cancel_if_succeed:
            self._set(status=JobStatus.CANCELLED)
            raise InvalidJobTransition
        if self.job.status is not JobStatus.RUNNING:
            raise InvalidJobTransition
        self._fence(expected_attempts)
        self.calls.append("succeed")
        return self._set(status=JobStatus.SUCCEEDED, output=dict(output))

    async def fail(
        self, namespace_id: uuid.UUID, job_id: uuid.UUID, error: Any, *, expected_attempts: int
    ) -> JobRead:
        self._fence(expected_attempts)
        self.calls.append("fail")
        return self._set(status=JobStatus.FAILED, error=dict(error))

    async def cancel(self, namespace_id: uuid.UUID, job_id: uuid.UUID) -> JobRead:
        self.calls.append("cancel")
        return self._set(status=JobStatus.CANCELLED)


class FakeStatus:
    def __init__(self, *, purging: bool = False) -> None:
        self.purging = purging

    async def is_purging(self, namespace_id: uuid.UUID) -> bool:
        return self.purging


def _job(status: JobStatus = JobStatus.QUEUED, **kw: Any) -> JobRead:
    base: dict[str, Any] = {
        "id": uuid.uuid4(),
        "namespace_id": NS,
        "pipeline": "t",
        "idempotency_key": "k",
        "status": status,
        "input": {"n": 2},
        "attempts": 0,
        "created_at": NOW,
        "updated_at": NOW,
    }
    return JobRead(**{**base, **kw})


def _runner(
    lifecycle: FakeLifecycle,
    run: Callable[[PipelineContext, In], Awaitable[Out]],
    *,
    status: FakeStatus | None = None,
    now: datetime = NOW,
    lease_grace_s: float = LEASE_GRACE_S,
) -> JobRunner:
    registry = PipelineRegistry()
    registry.register(PipelineRegistration(name="t", input_schema=In, output_schema=Out, run=run))
    purge = status or FakeStatus()

    class Ctx:
        namespace_id = NS
        job_id = lifecycle.job.id

        async def checkpoint(self) -> None:
            if await purge.is_purging(NS):
                raise JobCancelled

    return JobRunner(
        jobs=lifecycle,
        registry=registry,
        contexts=lambda ns, job, attempt: cast(PipelineContext, Ctx()),
        namespace_status=purge,
        max_attempts=MAX_ATTEMPTS,
        timeout_s=TIMEOUT_S,
        lease_grace_s=lease_grace_s,
        retry_delays=DELAYS,
        clock=lambda: now,
    )


async def _double(ctx: PipelineContext, job_input: In) -> Out:
    await ctx.checkpoint()
    return Out(doubled=job_input.n * 2)


async def test_run_succeeds_and_records_output() -> None:
    lc = FakeLifecycle(_job())

    outcome = await _runner(lc, _double).run(NS, lc.job.id)

    assert outcome is RunOutcome.SUCCEEDED
    assert lc.job.output == {"doubled": 4}
    assert lc.calls == ["start", "succeed"]


async def test_transient_failure_requeues_and_asks_for_retry() -> None:
    async def flaky(ctx: PipelineContext, job_input: In) -> Out:
        raise ModelUnavailable(ModelRole.GENERATOR, attempts=3)

    lc = FakeLifecycle(_job())

    with pytest.raises(RetryTask) as retry:
        await _runner(lc, flaky).run(NS, lc.job.id)

    assert retry.value.defer_s == DELAYS.for_attempt(1)
    assert lc.calls == ["start", "requeue"]


async def test_third_transient_failure_fails_with_model_unavailable() -> None:
    async def flaky(ctx: PipelineContext, job_input: In) -> Out:
        raise ModelUnavailable(ModelRole.GENERATOR, attempts=3)

    lc = FakeLifecycle(_job(attempts=MAX_ATTEMPTS - 1))

    outcome = await _runner(lc, flaky).run(NS, lc.job.id)

    assert outcome is RunOutcome.FAILED
    assert lc.job.error is not None
    assert lc.job.error["code"] == "model_unavailable"


async def test_content_not_ready_fails_the_job_without_retry() -> None:
    async def unready(ctx: PipelineContext, job_input: In) -> Out:
        raise ContentNotReady

    lc = FakeLifecycle(_job())

    outcome = await _runner(lc, unready).run(NS, lc.job.id)

    assert (outcome, lc.job.status) == (RunOutcome.FAILED, JobStatus.FAILED)
    assert lc.job.error is not None
    assert lc.job.error["code"] == "content_not_ready"


async def test_unexpected_error_fails_with_generic_code_and_no_detail() -> None:
    async def broken(ctx: PipelineContext, job_input: In) -> Out:
        raise RuntimeError("secret internal detail")

    lc = FakeLifecycle(_job())

    await _runner(lc, broken).run(NS, lc.job.id)

    assert lc.job.error is not None
    assert lc.job.error["code"] == "internal_error"
    assert "secret" not in str(lc.job.error)


async def test_purging_namespace_before_attempt_cancels_without_running() -> None:
    ran: list[int] = []

    async def spy(ctx: PipelineContext, job_input: In) -> Out:
        ran.append(1)
        return Out(doubled=0)

    lc = FakeLifecycle(_job())

    outcome = await _runner(lc, spy, status=FakeStatus(purging=True)).run(NS, lc.job.id)

    assert outcome is RunOutcome.CANCELLED
    assert ran == []
    assert lc.calls == ["cancel"]


async def test_purge_during_run_cancels_instead_of_writing_output() -> None:
    status = FakeStatus()

    async def purge_midway(ctx: PipelineContext, job_input: In) -> Out:
        status.purging = True
        await ctx.checkpoint()
        return Out(doubled=0)

    lc = FakeLifecycle(_job())

    outcome = await _runner(lc, purge_midway, status=status).run(NS, lc.job.id)

    assert outcome is RunOutcome.CANCELLED
    assert lc.job.status is JobStatus.CANCELLED
    assert lc.job.output is None


async def test_purge_between_pipeline_end_and_output_write_cancels() -> None:
    status = FakeStatus()

    async def finish_then_purge(ctx: PipelineContext, job_input: In) -> Out:
        status.purging = True
        return Out(doubled=1)

    lc = FakeLifecycle(_job())

    outcome = await _runner(lc, finish_then_purge, status=status).run(NS, lc.job.id)

    assert (outcome, lc.job.output) == (RunOutcome.CANCELLED, None)


async def test_namespace_purging_raised_by_a_fenced_write_cancels() -> None:
    async def purged(ctx: PipelineContext, job_input: In) -> Out:
        raise NamespacePurging

    lc = FakeLifecycle(_job())

    outcome = await _runner(lc, purged).run(NS, lc.job.id)

    assert outcome is RunOutcome.CANCELLED


async def test_attempt_within_lease_is_skipped_as_still_running() -> None:
    lc = FakeLifecycle(_job(JobStatus.RUNNING, attempts=1, started_at=NOW))

    outcome = await _runner(lc, _double, now=NOW + timedelta(seconds=TIMEOUT_S - 1)).run(
        NS, lc.job.id
    )

    assert outcome is RunOutcome.SKIPPED
    assert lc.calls == []


async def test_attempt_within_timeout_plus_lease_grace_is_not_reclaimed() -> None:
    lc = FakeLifecycle(_job(JobStatus.RUNNING, attempts=1, started_at=NOW))

    outcome = await _runner(lc, _double, now=NOW + timedelta(seconds=LEASE_S - 1)).run(
        NS, lc.job.id
    )

    assert outcome is RunOutcome.SKIPPED
    assert lc.calls == []


async def test_default_lease_grace_s_matches_sweep_default() -> None:
    lc = FakeLifecycle(_job(JobStatus.RUNNING, attempts=1, started_at=NOW))
    registry = PipelineRegistry()
    registry.register(
        PipelineRegistration(name="t", input_schema=In, output_schema=Out, run=_double)
    )
    runner = JobRunner(
        jobs=lc,
        registry=registry,
        contexts=lambda ns, job, attempt: cast(PipelineContext, object()),
        namespace_status=FakeStatus(),
        max_attempts=MAX_ATTEMPTS,
        timeout_s=TIMEOUT_S,
        retry_delays=DELAYS,
        clock=lambda: NOW + timedelta(seconds=TIMEOUT_S + DEFAULT_JOB_LEASE_GRACE_S - 1),
    )

    outcome = await runner.run(NS, lc.job.id)

    assert outcome is RunOutcome.SKIPPED
    assert lc.calls == []


async def test_attempt_past_lease_is_treated_as_stopped() -> None:
    lc = FakeLifecycle(_job(JobStatus.RUNNING, attempts=1, started_at=NOW))

    outcome = await _runner(lc, _double, now=NOW + timedelta(seconds=LEASE_S + 1)).run(
        NS, lc.job.id
    )

    assert outcome is RunOutcome.SUCCEEDED
    assert lc.calls == ["requeue", "start", "succeed"]
    assert lc.job.attempts == 2


async def test_attempt_claim_honors_custom_lease_grace_s() -> None:
    custom_grace_s = 15.0
    still_within = FakeLifecycle(_job(JobStatus.RUNNING, attempts=1, started_at=NOW))
    past_lease = FakeLifecycle(_job(JobStatus.RUNNING, attempts=1, started_at=NOW))

    skipped = await _runner(
        still_within,
        _double,
        now=NOW + timedelta(seconds=TIMEOUT_S + custom_grace_s - 1),
        lease_grace_s=custom_grace_s,
    ).run(NS, still_within.job.id)
    reclaimed = await _runner(
        past_lease,
        _double,
        now=NOW + timedelta(seconds=TIMEOUT_S + custom_grace_s + 1),
        lease_grace_s=custom_grace_s,
    ).run(NS, past_lease.job.id)

    assert skipped is RunOutcome.SKIPPED
    assert still_within.calls == []
    assert reclaimed is RunOutcome.SUCCEEDED
    assert past_lease.calls == ["requeue", "start", "succeed"]


async def test_stopped_attempts_past_the_limit_fail_the_job() -> None:
    lc = FakeLifecycle(_job(JobStatus.RUNNING, attempts=MAX_ATTEMPTS, started_at=NOW))

    outcome = await _runner(lc, _double, now=NOW + timedelta(seconds=LEASE_S + 1)).run(
        NS, lc.job.id
    )

    assert outcome is RunOutcome.FAILED
    assert lc.job.error is not None
    assert lc.job.error["code"] == "attempts_exhausted"


@pytest.mark.parametrize("status", [JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED])
async def test_finished_job_is_skipped(status: JobStatus) -> None:
    lc = FakeLifecycle(_job(status))

    outcome = await _runner(lc, _double).run(NS, lc.job.id)

    assert outcome is RunOutcome.SKIPPED
    assert lc.calls == []


async def test_pipeline_timeout_fails_with_job_timeout() -> None:
    import asyncio

    async def slow(ctx: PipelineContext, job_input: In) -> Out:
        await asyncio.sleep(10)
        return Out(doubled=0)

    lc = FakeLifecycle(_job())
    runner = _runner(lc, slow)
    runner._timeout_s = 0.01  # keep the test fast without sleeping a lease

    outcome = await runner.run(NS, lc.job.id)

    assert outcome is RunOutcome.FAILED
    assert lc.job.error is not None
    assert lc.job.error["code"] == "job_timeout"


def _take_over(lc: FakeLifecycle) -> None:
    """Another worker re-claims the job: the attempt counter moves past this attempt."""
    lc.job = lc.job.model_copy(update={"attempts": lc.job.attempts + 1})


async def test_old_attempt_cannot_succeed_over_a_newer_attempt() -> None:
    lc = FakeLifecycle(_job())

    async def outlives_its_lease(ctx: PipelineContext, job_input: In) -> Out:
        _take_over(lc)
        return Out(doubled=1)

    outcome = await _runner(lc, outlives_its_lease).run(NS, lc.job.id)

    assert outcome is RunOutcome.SKIPPED
    assert lc.calls == ["start"]
    assert (lc.job.status, lc.job.output, lc.job.error) == (JobStatus.RUNNING, None, None)


async def test_old_attempt_cannot_fail_over_a_newer_attempt() -> None:
    lc = FakeLifecycle(_job())

    async def broken_after_takeover(ctx: PipelineContext, job_input: In) -> Out:
        _take_over(lc)
        raise ContentNotReady

    outcome = await _runner(lc, broken_after_takeover).run(NS, lc.job.id)

    assert outcome is RunOutcome.SKIPPED
    assert lc.calls == ["start"]
    assert lc.job.error is None


async def test_old_attempt_timeout_cannot_fail_over_a_newer_attempt() -> None:
    import asyncio

    lc = FakeLifecycle(_job())

    async def slow(ctx: PipelineContext, job_input: In) -> Out:
        _take_over(lc)
        await asyncio.sleep(10)
        return Out(doubled=0)

    runner = _runner(lc, slow)
    runner._timeout_s = 0.01

    outcome = await runner.run(NS, lc.job.id)

    assert (outcome, lc.calls) == (RunOutcome.SKIPPED, ["start"])


async def test_old_attempt_cannot_requeue_over_a_newer_attempt() -> None:
    lc = FakeLifecycle(_job())

    async def flaky_after_takeover(ctx: PipelineContext, job_input: In) -> Out:
        _take_over(lc)
        raise ModelUnavailable(ModelRole.GENERATOR, attempts=3)

    outcome = await _runner(lc, flaky_after_takeover).run(NS, lc.job.id)  # no RetryTask

    assert outcome is RunOutcome.SKIPPED
    assert lc.calls == ["start"]


async def test_lost_claim_race_is_skipped() -> None:
    lc = FakeLifecycle(_job(JobStatus.RUNNING, attempts=1, started_at=NOW))
    original_requeue = lc.requeue

    async def racing_requeue(*args: Any, **kwargs: Any) -> JobRead:
        _take_over(lc)  # a second runner won the takeover first
        return await original_requeue(*args, **kwargs)

    lc.requeue = racing_requeue  # type: ignore[method-assign]  # test double

    outcome = await _runner(lc, _double, now=NOW + timedelta(seconds=LEASE_S + 1)).run(
        NS, lc.job.id
    )

    assert outcome is RunOutcome.SKIPPED
    assert lc.calls == []


async def test_writes_carry_the_attempt_number_that_was_started() -> None:
    lc = FakeLifecycle(_job(attempts=1))
    seen: list[int] = []
    original = lc.succeed

    async def spy(ns: uuid.UUID, job: uuid.UUID, output: Any, *, expected_attempts: int) -> JobRead:
        seen.append(expected_attempts)
        return await original(ns, job, output, expected_attempts=expected_attempts)

    lc.succeed = spy  # type: ignore[method-assign]  # test double

    await _runner(lc, _double).run(NS, lc.job.id)

    assert seen == [2]


@pytest.mark.parametrize(("attempts", "defer_s"), [(1, 7.0), (2, 14.0)])
async def test_transient_retry_delay_backs_off_with_the_attempt(
    attempts: int, defer_s: float
) -> None:
    async def flaky(ctx: PipelineContext, job_input: In) -> Out:
        raise ModelUnavailable(ModelRole.GENERATOR, attempts=3)

    lc = FakeLifecycle(_job(attempts=attempts - 1))

    with pytest.raises(RetryTask) as retry:
        await _runner(lc, flaky).run(NS, lc.job.id)

    assert retry.value.defer_s == defer_s


async def test_write_refused_because_a_purge_cancelled_the_job_is_cancelled() -> None:
    lc = FakeLifecycle(_job())
    lc.cancel_if_succeed = True

    outcome = await _runner(lc, _double).run(NS, lc.job.id)

    assert (outcome, lc.job.status) == (RunOutcome.CANCELLED, JobStatus.CANCELLED)


async def test_write_refused_because_the_lease_was_requeued_is_skipped_not_cancelled() -> None:
    lc = FakeLifecycle(_job())

    async def requeued_meanwhile(ctx: PipelineContext, job_input: In) -> Out:
        lc.job = lc.job.model_copy(update={"status": JobStatus.QUEUED})  # sweeper-style takeover
        return Out(doubled=1)

    outcome = await _runner(lc, requeued_meanwhile).run(NS, lc.job.id)

    assert outcome is RunOutcome.SKIPPED
    assert lc.job.status is JobStatus.QUEUED


def test_stored_error_payload_has_only_code_message_and_optional_data() -> None:
    from qumind.core.jobs.errors import InvalidJobInput, JobCancelled

    plain = error_payload(JobCancelled())
    with_data = error_payload(InvalidJobInput(data={"errors": []}))

    assert set(plain) == {"code", "message"}
    assert set(with_data) == {"code", "message", "data"}
