"""Job use cases for the API: resolve ``client_app -> namespace``, then submit or read a job.

The API layer passes the client app id and the namespace external key. Another client app's
namespace, a missing one, and one being purged are all ``NamespaceNotFound`` (404, never 403).
A job of another namespace is ``JobNotFound`` (404). Reads work on frozen namespaces.
``cancelled`` is internal (a purge set it, spec §6.3): such a job reads as ``NamespaceNotFound``.
"""

import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.ingestion.scope import namespace_scope
from qumind.core.jobs.commands import JobCommands
from qumind.core.jobs.errors import JobNotFound
from qumind.core.jobs.models import JobStatus
from qumind.core.jobs.repo import JobRepo
from qumind.core.jobs.schemas import JobRead, SubmitResult
from qumind.core.metering.schemas import JobUsageSummary
from qumind.core.tenancy.errors import NamespaceNotFound
from qumind.core.tenancy.service import NamespaceService

__all__ = ["JobDetail", "JobOperations"]


class UsageSummaries(Protocol):
    """Satisfied by ``MeteringService``."""

    async def summarize_job(
        self, session: AsyncSession, namespace_id: uuid.UUID, job_id: uuid.UUID
    ) -> JobUsageSummary: ...


@dataclass(frozen=True, slots=True)
class JobDetail:
    job: JobRead
    usage: JobUsageSummary


class JobOperations:
    def __init__(
        self,
        database: Database,
        commands: JobCommands,
        usage: UsageSummaries,
        namespaces: NamespaceService | None = None,
        repo: JobRepo | None = None,
    ) -> None:
        self._database = database
        self._commands = commands
        self._usage = usage
        self._namespaces = namespaces or NamespaceService()
        self._repo = repo or JobRepo()

    async def submit(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        *,
        pipeline: str,
        idempotency_key: str,
        job_input: Mapping[str, Any],
    ) -> SubmitResult:
        async with self._database.unit_of_work(RlsContext(client_app_id=client_app_id)) as session:
            namespace = await self._namespaces.get_by_external_key(
                session, client_app_id, namespace_key
            )
        result = await self._commands.submit(
            namespace, pipeline=pipeline, idempotency_key=idempotency_key, job_input=job_input
        )
        if result.job.status is JobStatus.CANCELLED:
            raise NamespaceNotFound
        return result

    async def get(
        self, client_app_id: uuid.UUID, namespace_key: str, job_id: uuid.UUID
    ) -> JobDetail:
        async with namespace_scope(
            self._database, self._namespaces, client_app_id, namespace_key
        ) as (session, namespace_id):
            row = await self._repo.get_by_id(session, namespace_id, job_id)
            if row is None:
                raise JobNotFound
            if row.status == JobStatus.CANCELLED:
                raise NamespaceNotFound
            usage = await self._usage.summarize_job(session, namespace_id, job_id)
        return JobDetail(job=JobRead.model_validate(row), usage=usage)
