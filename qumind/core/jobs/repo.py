"""Job data access. Takes a session from the unit of work; never opens transactions.

Every method takes ``namespace_id`` and filters by it, in addition to RLS. The app role may
only UPDATE ``status, output, error, attempts, started_at, finished_at, updated_at`` and
cannot DELETE (D31), so no method here does either.
"""

import uuid
from collections.abc import Collection, Mapping
from datetime import datetime
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.jobs.models import Job, JobStatus

_IDEMPOTENCY_CONSTRAINT = "uq_job_client_app_id_idempotency_key"


class JobRepo:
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
        """Insert a queued job; ``None`` when the key is taken (in any namespace of the app)."""
        stmt = (
            pg_insert(Job)
            .values(
                namespace_id=namespace_id,
                client_app_id=client_app_id,
                pipeline=pipeline,
                idempotency_key=idempotency_key,
                request_fingerprint=request_fingerprint,
                input=dict(job_input),
            )
            .on_conflict_do_nothing(constraint=_IDEMPOTENCY_CONSTRAINT)
            .returning(Job)
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    async def get_by_id(
        self, session: AsyncSession, namespace_id: uuid.UUID, job_id: uuid.UUID
    ) -> Job | None:
        stmt = select(Job).where(Job.namespace_id == namespace_id, Job.id == job_id)
        return (await session.execute(stmt)).scalar_one_or_none()

    async def get_by_idempotency_key(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        client_app_id: uuid.UUID,
        idempotency_key: str,
    ) -> Job | None:
        """The job with this key in ``namespace_id`` only (other namespaces are invisible)."""
        stmt = select(Job).where(
            Job.namespace_id == namespace_id,
            Job.client_app_id == client_app_id,
            Job.idempotency_key == idempotency_key,
        )
        return (await session.execute(stmt)).scalar_one_or_none()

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
    ) -> Job | None:
        """Compare-and-set the status; ``None`` when the job is missing or not in ``from_statuses``.

        ``expected_attempts`` fences the write to one attempt (spec §6.13): the row only moves
        while ``attempts`` still equals it, so an attempt that outlived its lease cannot write
        over its successor. Optional fields left as ``None`` are not touched. ``clear_run_state``
        (a retry re-queue) resets ``output``, ``error``, ``started_at`` and ``finished_at``.
        """
        values: dict[str, Any] = {
            "status": to_status.value,
            "attempts": Job.attempts + attempts_increment,
            "updated_at": func.now(),
        }
        if clear_run_state:
            values |= {"output": None, "error": None, "started_at": None, "finished_at": None}
        given = {
            "output": None if output is None else dict(output),
            "error": None if error is None else dict(error),
            "started_at": started_at,
            "finished_at": finished_at,
        }
        values |= {key: value for key, value in given.items() if value is not None}
        conditions = [
            Job.namespace_id == namespace_id,
            Job.id == job_id,
            Job.status.in_([s.value for s in from_statuses]),
        ]
        if expected_attempts is not None:
            conditions.append(Job.attempts == expected_attempts)
        stmt = (
            update(Job)
            .where(*conditions)
            .values(**values)
            .returning(Job)
            .execution_options(synchronize_session=False)
        )
        return (await session.execute(stmt)).scalar_one_or_none()
