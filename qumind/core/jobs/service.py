"""Job submission and lifecycle (spec §6.7, D17, D19; plan A6, A7).

Submission order: namespace active (``409 namespace_frozen``), input validated against the
pipeline schema (``422 invalid_job_input``), idempotency lookup, ``prevalidate`` (outside any
transaction), then one fenced write transaction. The idempotency key is unique per client
app, so a key held by another namespace of the same app is invisible to namespace-scoped
reads; the insert reports the clash and the service turns it into
``409 idempotency_key_conflict``.

Every job write opens its transaction through the namespace write fence (D17), except
``cancel``: setting ``cancelled`` is the only write allowed while a namespace is purging, so
it takes the same ``FOR SHARE`` row lock but tolerates the ``purging`` status.
"""

import hashlib
import json
import uuid
from collections.abc import Awaitable, Callable, Collection, Mapping
from contextlib import AbstractAsyncContextManager
from datetime import UTC, datetime
from typing import Any, Final, Protocol

from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.db.rls import RlsContext
from qumind.core.ingestion.tasks import TaskEnqueuer, enqueue_after_commit
from qumind.core.jobs.errors import (
    INPUT_SCHEMA_INVALID_REASON,
    IdempotencyKeyConflict,
    InvalidJobInput,
    InvalidJobTransition,
    JobLeaseLost,
    JobNotFound,
)
from qumind.core.jobs.models import Job, JobStatus
from qumind.core.jobs.pipeline import PipelineContext
from qumind.core.jobs.registry import PipelineRegistry
from qumind.core.jobs.repo import JobRepo
from qumind.core.jobs.schemas import JobRead, SubmitResult
from qumind.core.jobs.tasks import DELIVER_WEBHOOK_TASK, webhook_args, webhook_queue_id
from qumind.core.jobs.webhooks import notifies
from qumind.core.tenancy.repo import NamespaceRepo
from qumind.core.tenancy.schemas import NamespaceRead
from qumind.core.tenancy.service import acquire_write_fence, require_active

__all__ = [
    "ALLOWED_TRANSITIONS",
    "JobService",
    "JobStore",
    "lock_namespace_for_cancel",
    "request_fingerprint",
]

type NamespaceLock = Callable[[AsyncSession, uuid.UUID], Awaitable[None]]
type PrevalidateContextFactory = Callable[[uuid.UUID], PipelineContext]

ALLOWED_TRANSITIONS: Final[Mapping[JobStatus, frozenset[JobStatus]]] = {
    JobStatus.QUEUED: frozenset({JobStatus.RUNNING, JobStatus.FAILED, JobStatus.CANCELLED}),
    JobStatus.RUNNING: frozenset(
        {JobStatus.QUEUED, JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED}
    ),
    JobStatus.SUCCEEDED: frozenset(),
    JobStatus.FAILED: frozenset(),
    JobStatus.CANCELLED: frozenset(),
}


class DeliveryScheduler(Protocol):
    """Satisfied by ``WebhookScheduler``: writes the delivery row in the caller's transaction."""

    async def schedule(
        self,
        session: AsyncSession,
        *,
        namespace_id: uuid.UUID,
        client_app_id: uuid.UUID,
        job_id: uuid.UUID,
    ) -> uuid.UUID | None: ...


class UnitOfWork(Protocol):
    def unit_of_work(self, context: RlsContext) -> AbstractAsyncContextManager[AsyncSession]: ...


class JobStore(Protocol):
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
    ) -> Job | None: ...

    async def get_by_id(
        self, session: AsyncSession, namespace_id: uuid.UUID, job_id: uuid.UUID
    ) -> Job | None: ...

    async def get_by_idempotency_key(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        client_app_id: uuid.UUID,
        idempotency_key: str,
    ) -> Job | None: ...

    async def transition(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        job_id: uuid.UUID,
        *,
        from_statuses: Collection[JobStatus],
        to_status: JobStatus,
        attempts_increment: int = 0,
        output: Mapping[str, Any] | None = None,
        error: Mapping[str, Any] | None = None,
        started_at: datetime | None = None,
        finished_at: datetime | None = None,
        clear_run_state: bool = False,
        expected_attempts: int | None = None,
    ) -> Job | None: ...


def request_fingerprint(pipeline: str, normalized_input: Mapping[str, Any]) -> str:
    """Stable hash of the request, telling a true retry from a conflicting key reuse (A6)."""
    canonical = json.dumps(
        {"pipeline": pipeline, "input": normalized_input},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


async def lock_namespace_for_cancel(session: AsyncSession, namespace_id: uuid.UUID) -> None:
    """``FOR SHARE`` on the namespace row, allowing ``purging`` (D17). A missing row means
    the namespace (and its jobs) is gone."""
    status = await NamespaceRepo().lock_status_for_share(session, namespace_id)
    if status is None:
        raise JobNotFound


def _validation_data(error: ValidationError) -> dict[str, object]:
    """Field paths and messages only; never the submitted values."""
    return {
        "reason": INPUT_SCHEMA_INVALID_REASON,
        "errors": [
            {"loc": [str(part) for part in item["loc"]], "message": item["msg"]}
            for item in error.errors(include_input=False, include_url=False)
        ],
    }


class JobService:
    def __init__(
        self,
        db: UnitOfWork,
        registry: PipelineRegistry,
        *,
        context_factory: PrevalidateContextFactory,
        repo: JobStore | None = None,
        fence: NamespaceLock = acquire_write_fence,
        cancel_lock: NamespaceLock = lock_namespace_for_cancel,
        webhooks: DeliveryScheduler | None = None,
        queue: TaskEnqueuer | None = None,
    ) -> None:
        self._db = db
        self._registry = registry
        self._context_factory = context_factory
        self._repo: JobStore = repo or JobRepo()
        self._fence = fence
        self._cancel_lock = cancel_lock
        self._webhooks = webhooks
        self._queue = queue

    # Submission ------------------------------------------------------------------

    async def submit(
        self,
        namespace: NamespaceRead,
        *,
        pipeline: str,
        idempotency_key: str,
        job_input: Mapping[str, Any],
    ) -> SubmitResult:
        require_active(namespace)
        registration = self._registry.get(pipeline)
        try:
            parsed = registration.input_schema.model_validate(job_input)
        except ValidationError as e:
            raise InvalidJobInput(data=_validation_data(e)) from e
        normalized: dict[str, Any] = parsed.model_dump(mode="json")
        fingerprint = request_fingerprint(pipeline, normalized)

        async with self._db.unit_of_work(namespace.rls_context()) as session:
            existing = await self._repo.get_by_idempotency_key(
                session, namespace.id, namespace.client_app_id, idempotency_key
            )
        if existing is not None:
            return self._replay(existing, fingerprint)

        if registration.prevalidate is not None:
            await registration.prevalidate(self._context_factory(namespace.id), parsed)

        async with self._db.unit_of_work(namespace.rls_context()) as session:
            await self._fence(session, namespace.id)
            created = await self._repo.insert_if_absent(
                session,
                namespace.id,
                namespace.client_app_id,
                pipeline=pipeline,
                idempotency_key=idempotency_key,
                request_fingerprint=fingerprint,
                job_input=normalized,
            )
            if created is not None:
                return SubmitResult(JobRead.model_validate(created), is_duplicate=False)
            racing = await self._repo.get_by_idempotency_key(
                session, namespace.id, namespace.client_app_id, idempotency_key
            )
        if racing is None:  # held by another namespace of the same client app
            raise IdempotencyKeyConflict
        return self._replay(racing, fingerprint)

    @staticmethod
    def _replay(existing: Job, fingerprint: str) -> SubmitResult:
        if existing.request_fingerprint != fingerprint:
            raise IdempotencyKeyConflict
        return SubmitResult(JobRead.model_validate(existing), is_duplicate=True)

    # Reads -----------------------------------------------------------------------

    async def get(self, namespace_id: uuid.UUID, job_id: uuid.UUID) -> JobRead:
        async with self._db.unit_of_work(RlsContext(namespace_id=namespace_id)) as session:
            job = await self._repo.get_by_id(session, namespace_id, job_id)
        if job is None:
            raise JobNotFound
        return JobRead.model_validate(job)

    # Lifecycle -------------------------------------------------------------------

    async def start_attempt(
        self, namespace_id: uuid.UUID, job_id: uuid.UUID, *, expected_attempts: int
    ) -> JobRead:
        """``queued`` to ``running``; counts the attempt and stamps its start (the lease).

        Every lifecycle write below carries the attempt number the caller believes is current
        (``expected_attempts``); a write from any other attempt raises ``JobLeaseLost``.
        """
        return await self._move(
            namespace_id,
            job_id,
            JobStatus.RUNNING,
            expected_attempts=expected_attempts,
            attempts_increment=1,
            started_at=datetime.now(UTC),
        )

    async def requeue(
        self, namespace_id: uuid.UUID, job_id: uuid.UUID, *, expected_attempts: int
    ) -> JobRead:
        """``running`` to ``queued`` for a retry after a transient failure."""
        return await self._move(
            namespace_id,
            job_id,
            JobStatus.QUEUED,
            expected_attempts=expected_attempts,
            clear_run_state=True,
        )

    async def succeed(
        self,
        namespace_id: uuid.UUID,
        job_id: uuid.UUID,
        output: Mapping[str, Any],
        *,
        expected_attempts: int,
    ) -> JobRead:
        return await self._move(
            namespace_id,
            job_id,
            JobStatus.SUCCEEDED,
            expected_attempts=expected_attempts,
            output=output,
            finished_at=datetime.now(UTC),
        )

    async def fail(
        self,
        namespace_id: uuid.UUID,
        job_id: uuid.UUID,
        error: Mapping[str, Any],
        *,
        expected_attempts: int,
    ) -> JobRead:
        return await self._move(
            namespace_id,
            job_id,
            JobStatus.FAILED,
            expected_attempts=expected_attempts,
            error=error,
            finished_at=datetime.now(UTC),
        )

    async def cancel(self, namespace_id: uuid.UUID, job_id: uuid.UUID) -> JobRead:
        """``queued|running`` to ``cancelled`` (purge, D17). Allowed while purging; repeatable."""
        return await self._move(
            namespace_id,
            job_id,
            JobStatus.CANCELLED,
            finished_at=datetime.now(UTC),
            fenced=False,
        )

    async def _move(
        self,
        namespace_id: uuid.UUID,
        job_id: uuid.UUID,
        to_status: JobStatus,
        *,
        fenced: bool = True,
        expected_attempts: int | None = None,
        **changes: Any,  # noqa: ANN401  # forwarded to JobStore.transition, which types them
    ) -> JobRead:
        sources = [s for s, targets in ALLOWED_TRANSITIONS.items() if to_status in targets]
        delivery_id: uuid.UUID | None = None
        async with self._db.unit_of_work(RlsContext(namespace_id=namespace_id)) as session:
            if fenced:
                await self._fence(session, namespace_id)
            else:
                await self._cancel_lock(session, namespace_id)
            moved = await self._repo.transition(
                session,
                namespace_id,
                job_id,
                from_statuses=sources,
                to_status=to_status,
                expected_attempts=expected_attempts,
                **changes,
            )
            if moved is not None:
                delivery_id = await self._schedule_webhook(session, moved, to_status)
            else:
                current = await self._repo.get_by_id(session, namespace_id, job_id)
        if moved is not None:
            await self._enqueue_webhook(namespace_id, delivery_id)
            return JobRead.model_validate(moved)
        if current is None:
            raise JobNotFound
        if expected_attempts is not None and current.attempts != expected_attempts:
            raise JobLeaseLost
        if current.status == to_status and to_status is JobStatus.CANCELLED:
            return JobRead.model_validate(current)
        raise InvalidJobTransition(data={"status": current.status, "requested": to_status.value})

    async def _schedule_webhook(
        self, session: AsyncSession, job: Job, to_status: JobStatus
    ) -> uuid.UUID | None:
        """The delivery row joins the terminal write; ``cancelled`` is never announced (D17)."""
        if self._webhooks is None or not notifies(to_status):
            return None
        return await self._webhooks.schedule(
            session,
            namespace_id=job.namespace_id,
            client_app_id=job.client_app_id,
            job_id=job.id,
        )

    async def _enqueue_webhook(
        self, namespace_id: uuid.UUID, delivery_id: uuid.UUID | None
    ) -> None:
        """Deliver promptly. A failed enqueue is logged; the sweeper finds the due row."""
        if self._queue is None or delivery_id is None:
            return
        await enqueue_after_commit(
            self._queue,
            DELIVER_WEBHOOK_TASK,
            webhook_args(namespace_id, delivery_id),
            job_id=webhook_queue_id(delivery_id),
        )
