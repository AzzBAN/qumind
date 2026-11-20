"""Metering: a ``UsageRecorder`` bound to a usage source, plus usage summaries.

Each recorded attempt is written in its **own** short transaction (RLS context set, write
fence first), never in the caller's step transaction. A rolled-back step therefore cannot
erase the rows of failed calls, which were real GPU time (O6).
"""

import uuid
from collections.abc import Mapping
from contextlib import AbstractAsyncContextManager
from typing import Protocol

from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.config import ModelRole, ModelRoleSettings
from qumind.core.db.rls import RlsContext
from qumind.core.metering.cost import cost_micros_for
from qumind.core.metering.repo import UsageRepo
from qumind.core.metering.schemas import JobUsageSummary, UsageSourceRef
from qumind.core.observability import get_logger
from qumind.core.tenancy.errors import NamespacePurging
from qumind.core.tenancy.service import acquire_write_fence
from qumind.core.usage_types import ModelCallUsage

_log = get_logger(__name__)


class UnitOfWorkFactory(Protocol):
    def unit_of_work(self, context: RlsContext) -> AbstractAsyncContextManager[AsyncSession]: ...


class UsageStore(Protocol):
    async def insert(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        source: UsageSourceRef,
        usage: ModelCallUsage,
        *,
        cost_micros: int,
        currency: str,
    ) -> None: ...

    async def summarize_job(
        self, session: AsyncSession, namespace_id: uuid.UUID, job_id: uuid.UUID
    ) -> JobUsageSummary: ...


class MeteringRecorder:
    """Implements ``UsageRecorder`` for a job attempt, an indexed document, or a sync request."""

    def __init__(
        self,
        db: UnitOfWorkFactory,
        source: UsageSourceRef,
        models: Mapping[ModelRole, ModelRoleSettings],
        currency: str,
        repo: UsageStore | None = None,
    ) -> None:
        self._db = db
        self._source = source
        self._models = models
        self._currency = currency
        self._repo: UsageStore = repo or UsageRepo()

    async def record(self, usage: ModelCallUsage) -> None:
        """Price and persist one attempt; database errors propagate (a call must be metered).

        If the namespace is gone or purging, the row is dropped with a warning instead of
        raising: the model call already happened, a purge deletes the namespace's usage rows
        anyway (spec D17), and raising here would replace a good model result with a
        purge error. The job's own fenced writes still observe the purge.
        """
        namespace_id = self._source.namespace_id
        cost = cost_micros_for(usage, self._models)
        try:
            async with self._db.unit_of_work(RlsContext(namespace_id=namespace_id)) as session:
                await acquire_write_fence(session, namespace_id)
                await self._repo.insert(
                    session,
                    namespace_id,
                    self._source,
                    usage,
                    cost_micros=cost,
                    currency=self._currency,
                )
        except NamespacePurging:
            _log.warning(
                "usage_dropped_namespace_purging",
                namespace_id=str(namespace_id),
                role=usage.role.value,
                call_id=str(usage.call_id),
            )


class MeteringService:
    """Factory for bound recorders and reader of usage summaries."""

    def __init__(
        self,
        db: UnitOfWorkFactory,
        models: Mapping[ModelRole, ModelRoleSettings],
        currency: str,
        repo: UsageStore | None = None,
    ) -> None:
        self._db = db
        self._models = models
        self._currency = currency
        self._repo: UsageStore = repo or UsageRepo()

    def recorder_for(self, source: UsageSourceRef) -> MeteringRecorder:
        return MeteringRecorder(self._db, source, self._models, self._currency, self._repo)

    async def summarize_job(
        self, session: AsyncSession, namespace_id: uuid.UUID, job_id: uuid.UUID
    ) -> JobUsageSummary:
        return await self._repo.summarize_job(session, namespace_id, job_id)
