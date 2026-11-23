"""One attempt of a pipeline job (spec §6.7, §7; D17).

``JobRunner.run`` is what the ``run_job`` task executes. The database is the source of truth
for job state; the queue only carries the work, so every state change goes through
``JobService`` (fenced writes, compare-and-set transitions).

Per attempt: skip finished jobs, cancel when the namespace is purging, treat a ``running`` job
whose lease (attempt timeout plus grace) ran out as a stopped attempt, count the attempt, run the
pipeline under the timeout, and re-check the namespace before writing the output. A transient
model failure re-queues the job and asks the queue for a retry until ``max_attempts``, then the
job fails with ``model_unavailable``. A purge cancels the job and never produces a failure.
"""

import asyncio
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any, Protocol

from qumind.core.config import DEFAULT_JOB_LEASE_GRACE_S
from qumind.core.errors import QumindError
from qumind.core.jobs.errors import (
    InvalidJobTransition,
    JobCancelled,
    JobLeaseLost,
    JobNotFound,
)
from qumind.core.jobs.models import JobStatus
from qumind.core.jobs.pipeline import NamespaceStatusReader, PipelineContext
from qumind.core.jobs.registry import PipelineRegistry
from qumind.core.jobs.schemas import JobRead
from qumind.core.jobs.tasks import RetryDelays, RetryTask
from qumind.core.llm.errors import ModelUnavailable
from qumind.core.observability import get_logger, span
from qumind.core.tenancy.errors import NamespacePurging

__all__ = ["JobLifecycle", "JobRunner", "RunOutcome", "error_payload"]

_log = get_logger(__name__)

ATTEMPTS_EXHAUSTED = "attempts_exhausted"
JOB_TIMEOUT = "job_timeout"
INTERNAL_ERROR = "internal_error"
_TERMINAL = frozenset({JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED})

type ContextFactory = Callable[[uuid.UUID, uuid.UUID, int], PipelineContext]


class RunOutcome(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"  # finished already, missing, or another attempt holds the lease


class JobLifecycle(Protocol):
    """Satisfied by ``JobService``. Writes carry ``expected_attempts``: the attempt number the
    caller holds, so a write from an attempt that lost its lease raises ``JobLeaseLost``."""

    async def get(self, namespace_id: uuid.UUID, job_id: uuid.UUID) -> JobRead: ...
    async def start_attempt(
        self, namespace_id: uuid.UUID, job_id: uuid.UUID, *, expected_attempts: int
    ) -> JobRead: ...
    async def requeue(
        self, namespace_id: uuid.UUID, job_id: uuid.UUID, *, expected_attempts: int
    ) -> JobRead: ...
    async def succeed(
        self,
        namespace_id: uuid.UUID,
        job_id: uuid.UUID,
        output: dict[str, Any],
        *,
        expected_attempts: int,
    ) -> JobRead: ...
    async def fail(
        self,
        namespace_id: uuid.UUID,
        job_id: uuid.UUID,
        error: dict[str, Any],
        *,
        expected_attempts: int,
    ) -> JobRead: ...
    async def cancel(self, namespace_id: uuid.UUID, job_id: uuid.UUID) -> JobRead: ...


def error_payload(error: QumindError) -> dict[str, Any]:
    """The job ``error`` value: stable code, generic message, client-safe ``data``."""
    value: dict[str, Any] = {"code": error.code, "message": error.message}
    if error.data:
        value["data"] = dict(error.data)
    return value


def _generic_error(code: str, message: str) -> dict[str, Any]:
    return {"code": code, "message": message}


class JobRunner:
    def __init__(
        self,
        *,
        jobs: JobLifecycle,
        registry: PipelineRegistry,
        contexts: ContextFactory,
        namespace_status: NamespaceStatusReader,
        max_attempts: int,
        timeout_s: float,
        retry_delays: RetryDelays,
        lease_grace_s: float = DEFAULT_JOB_LEASE_GRACE_S,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._jobs = jobs
        self._registry = registry
        self._contexts = contexts
        self._status = namespace_status
        self._max_attempts = max_attempts
        self._timeout_s = timeout_s
        self._lease_grace_s = lease_grace_s
        self._retry_delays = retry_delays
        self._clock = clock

    async def run(self, namespace_id: uuid.UUID, job_id: uuid.UUID) -> RunOutcome:
        """Run one attempt. Raises ``RetryTask`` after a transient failure with attempts left."""
        try:
            job = await self._jobs.get(namespace_id, job_id)
        except JobNotFound:
            _log.warning("job_missing", job_id=str(job_id))
            return RunOutcome.SKIPPED
        if job.status in _TERMINAL:
            return RunOutcome.SKIPPED
        if await self._status.is_purging(namespace_id):
            return await self._cancel(namespace_id, job_id)
        try:
            claimed = await self._claim(job)
            if isinstance(claimed, RunOutcome):
                return claimed
            with span(
                "job.run",
                job_id=str(claimed.id),
                namespace_id=str(claimed.namespace_id),
                pipeline=claimed.pipeline,
                attempt=claimed.attempts,
            ):
                return await self._attempt(claimed)
        except (JobCancelled, NamespacePurging):
            return await self._cancel(namespace_id, job_id)
        except JobLeaseLost:
            return self._lease_lost(job_id)

    @staticmethod
    def _lease_lost(job_id: uuid.UUID) -> RunOutcome:
        """A newer attempt owns the job: this one writes nothing more (spec §6.13)."""
        _log.warning("job_attempt_lease_lost", job_id=str(job_id))
        return RunOutcome.SKIPPED

    async def _claim(self, job: JobRead) -> JobRead | RunOutcome:
        """Count the attempt (``queued`` to ``running``), recovering a stopped attempt first."""
        if job.status is JobStatus.RUNNING:
            started = job.started_at
            lease = timedelta(seconds=self._timeout_s + self._lease_grace_s)
            if started is not None and self._clock() < started + lease:
                _log.info("job_attempt_running_elsewhere", job_id=str(job.id))
                return RunOutcome.SKIPPED
            _log.warning("job_attempt_lease_expired", job_id=str(job.id), attempts=job.attempts)
            await self._jobs.requeue(job.namespace_id, job.id, expected_attempts=job.attempts)
        if job.attempts >= self._max_attempts:
            return await self._exhausted(job)
        return await self._jobs.start_attempt(
            job.namespace_id, job.id, expected_attempts=job.attempts
        )

    async def _exhausted(self, job: JobRead) -> RunOutcome:
        error = _generic_error(ATTEMPTS_EXHAUSTED, "The job could not complete in time")
        return await self._finish_failed(job, error)

    async def _attempt(self, job: JobRead) -> RunOutcome:
        registration = self._registry.get(job.pipeline)
        context = self._contexts(job.namespace_id, job.id, job.attempts)
        try:
            job_input = registration.input_schema.model_validate(job.input)
            async with asyncio.timeout(self._timeout_s):
                output = await registration.run(context, job_input)
            await context.checkpoint()  # purge check before the output is written (D17)
            payload: dict[str, Any] = registration.output_schema.model_validate(output).model_dump(
                mode="json"
            )
            await self._jobs.succeed(
                job.namespace_id, job.id, payload, expected_attempts=job.attempts
            )
        except (JobCancelled, NamespacePurging, JobLeaseLost):
            raise
        except InvalidJobTransition:
            return await self._refused_write(job)
        except ModelUnavailable as error:
            return await self._transient(job, error)
        except TimeoutError:
            error_value = _generic_error(JOB_TIMEOUT, "The job took too long")
            return await self._finish_failed(job, error_value)
        except QumindError as error:
            return await self._finish_failed(job, error_payload(error))
        except Exception:
            _log.exception("job_failed_unexpectedly", job_id=str(job.id))
            generic = _generic_error(INTERNAL_ERROR, "An internal error occurred")
            return await self._finish_failed(job, generic)
        return RunOutcome.SUCCEEDED

    async def _refused_write(self, job: JobRead) -> RunOutcome:
        """The status no longer allows this attempt's write: cancelled by a purge, or the job
        was re-queued under it (lease taken over)."""
        try:
            current = await self._jobs.get(job.namespace_id, job.id)
        except JobNotFound:
            return RunOutcome.CANCELLED
        if current.status is JobStatus.CANCELLED:
            return RunOutcome.CANCELLED
        return self._lease_lost(job.id)

    async def _transient(self, job: JobRead, error: ModelUnavailable) -> RunOutcome:
        if job.attempts < self._max_attempts:
            try:
                await self._jobs.requeue(job.namespace_id, job.id, expected_attempts=job.attempts)
            except JobLeaseLost:
                return self._lease_lost(job.id)
            raise RetryTask(self._retry_delays.for_attempt(job.attempts)) from error
        return await self._finish_failed(job, error_payload(error))

    async def _finish_failed(self, job: JobRead, error: dict[str, Any]) -> RunOutcome:
        try:
            await self._jobs.fail(job.namespace_id, job.id, error, expected_attempts=job.attempts)
        except NamespacePurging:
            return await self._cancel(job.namespace_id, job.id)
        except JobLeaseLost:
            return self._lease_lost(job.id)
        except InvalidJobTransition:
            return await self._refused_write(job)
        return RunOutcome.FAILED

    async def _cancel(self, namespace_id: uuid.UUID, job_id: uuid.UUID) -> RunOutcome:
        """Purge stops the job: cancelled, and no failure (so no webhook, D17)."""
        try:
            await self._jobs.cancel(namespace_id, job_id)
        except InvalidJobTransition:
            _log.info("job_cancel_not_needed", job_id=str(job_id))
        return RunOutcome.CANCELLED
