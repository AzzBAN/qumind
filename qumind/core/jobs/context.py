"""Worker-side implementations of what a pipeline sees: ``PipelineContext`` and its ports.

Retrieval and the namespace status check each open their own short unit of work in the job's
namespace RLS context (``app.namespace_id`` only, D24), so a pipeline never holds a session.
``plan`` raises ``ContentNotReady`` when none of the scope's collections holds an indexed
document (spec §6.7: readiness is checked at run time). A scope that merely selects nothing
(a path prefix, a topic with no matches) returns an empty context instead.
"""

import uuid
from collections.abc import Sequence
from contextlib import AbstractAsyncContextManager
from typing import Protocol

from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.db.rls import RlsContext
from qumind.core.jobs.errors import ContentNotReady
from qumind.core.jobs.pipeline import PipelineContext
from qumind.core.llm.gateway import ModelGateway
from qumind.core.llm.usage import UsageRecorder
from qumind.core.metering.schemas import JobUsage, UsageSourceRef
from qumind.core.observability import get_logger
from qumind.core.retrieval.budget import TokenBudget
from qumind.core.retrieval.planner import plan_scope_retrieval
from qumind.core.retrieval.repo import RetrievalRepo
from qumind.core.retrieval.schemas import RetrievalScope, RetrievedContext
from qumind.core.retrieval.targeted import TargetedRetriever
from qumind.core.tenancy.models import NamespaceStatus
from qumind.core.tenancy.repo import NamespaceRepo

__all__ = [
    "DbNamespaceStatus",
    "DbRetrieval",
    "PipelineContextFactory",
    "RecorderSource",
    "UnitOfWork",
]

# prevalidate runs at submission, before a job row exists; it gets this placeholder id.
PREVALIDATE_JOB_ID = uuid.UUID(int=0)


class UnitOfWork(Protocol):
    def unit_of_work(self, context: RlsContext) -> AbstractAsyncContextManager[AsyncSession]: ...


class RecorderSource(Protocol):
    """Satisfied by ``MeteringService``."""

    def recorder_for(self, source: UsageSourceRef) -> UsageRecorder: ...


class DbNamespaceStatus:
    """``NamespaceStatusReader`` over a short read transaction (no lock; fences take those)."""

    def __init__(self, db: UnitOfWork, repo: NamespaceRepo | None = None) -> None:
        self._db = db
        self._repo = repo or NamespaceRepo()

    async def is_purging(self, namespace_id: uuid.UUID) -> bool:
        async with self._db.unit_of_work(RlsContext(namespace_id=namespace_id)) as session:
            status = await self._repo.lock_status_for_share(session, namespace_id)
        return status is None or status == NamespaceStatus.PURGING


class DbRetrieval:
    """``RetrievalPort`` for one job: strategies from ``core.retrieval`` in their own sessions."""

    def __init__(
        self,
        db: UnitOfWork,
        namespace_id: uuid.UUID,
        targeted: TargetedRetriever,
        readiness: RetrievalRepo | None = None,
    ) -> None:
        self._db = db
        self._namespace_id = namespace_id
        self._targeted = targeted
        self._readiness = readiness or RetrievalRepo()

    async def plan(
        self,
        scope: RetrievalScope,
        budget: TokenBudget,
        *,
        recent_topic_ids: Sequence[uuid.UUID] = (),
        max_groups: int | None = None,
    ) -> RetrievedContext:
        self._require_own_namespace(scope)
        async with self._db.unit_of_work(RlsContext(namespace_id=self._namespace_id)) as session:
            if not await self._readiness.has_indexed_documents(
                session, scope.namespace_id, scope.collection_ids
            ):
                raise ContentNotReady
            return await plan_scope_retrieval(
                session,
                scope,
                budget,
                recent_topic_ids=recent_topic_ids,
                max_groups=max_groups,
            )

    async def targeted(
        self, scope: RetrievalScope, topic_ids: Sequence[uuid.UUID], budget: TokenBudget
    ) -> RetrievedContext:
        self._require_own_namespace(scope)
        async with self._db.unit_of_work(RlsContext(namespace_id=self._namespace_id)) as session:
            return await self._targeted.retrieve(session, scope, topic_ids, budget)

    def _require_own_namespace(self, scope: RetrievalScope) -> None:
        if scope.namespace_id != self._namespace_id:
            msg = "retrieval scope names a namespace other than the job's"
            raise ValueError(msg)


class PipelineContextFactory:
    def __init__(
        self,
        *,
        db: UnitOfWork,
        gateway: ModelGateway,
        recorders: RecorderSource,
        targeted: TargetedRetriever,
        status: DbNamespaceStatus | None = None,
    ) -> None:
        self._db = db
        self._gateway = gateway
        self._recorders = recorders
        self._targeted = targeted
        self._status = status or DbNamespaceStatus(db)

    def for_attempt(
        self, namespace_id: uuid.UUID, job_id: uuid.UUID, attempt: int
    ) -> PipelineContext:
        """Context of one job attempt; its model calls are metered against ``attempt``."""
        source = JobUsage(namespace_id=namespace_id, job_id=job_id, job_attempt=attempt)
        return self._build(namespace_id, job_id, self._recorders.recorder_for(source))

    def for_prevalidate(self, namespace_id: uuid.UUID) -> PipelineContext:
        """Context for ``prevalidate``: cheap checks only, so any model call is a bug."""
        return self._build(namespace_id, PREVALIDATE_JOB_ID, _RejectingRecorder())

    def _build(
        self, namespace_id: uuid.UUID, job_id: uuid.UUID, recorder: UsageRecorder
    ) -> PipelineContext:
        return PipelineContext(
            namespace_id=namespace_id,
            job_id=job_id,
            gateway=self._gateway,
            retrieval=DbRetrieval(self._db, namespace_id, self._targeted),
            recorder=recorder,
            logger=get_logger("qumind.jobs").bind(
                namespace_id=str(namespace_id), job_id=str(job_id)
            ),
            namespace_status=self._status,
        )


class _RejectingRecorder:
    async def record(self, usage: object) -> None:
        msg = "prevalidate must not call a model"
        raise RuntimeError(msg)
