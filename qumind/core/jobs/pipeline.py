"""Pipeline contract (plan B11, A7; spec §6.7, D17).

A pipeline is one ``PipelineRegistration`` that ``core.jobs`` discovers by entry point. The
contract names no ORM session: retrieval and the namespace status check are Protocols that
the worker implements over a session of its own. ``core.jobs`` knows nothing about what a
pipeline does.
"""

import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel
from structlog.stdlib import BoundLogger

from qumind.core.jobs.errors import JobCancelled
from qumind.core.llm.gateway import ModelGateway
from qumind.core.llm.usage import UsageRecorder
from qumind.core.retrieval.budget import TokenBudget
from qumind.core.retrieval.schemas import RetrievalScope, RetrievedContext

__all__ = [
    "NamespaceStatusReader",
    "PipelineContext",
    "PipelineRegistration",
    "RetrievalPort",
]


class RetrievalPort(Protocol):
    """Retrieval as a pipeline sees it: strategies only, scoped by ``RetrievalScope``."""

    async def plan(
        self,
        scope: RetrievalScope,
        budget: TokenBudget,
        *,
        recent_topic_ids: Sequence[uuid.UUID] = (),
        max_groups: int | None = None,
    ) -> RetrievedContext:
        """``full_scope`` when it fits ``budget``, otherwise ``coverage``."""
        ...

    async def targeted(
        self, scope: RetrievalScope, topic_ids: Sequence[uuid.UUID], budget: TokenBudget
    ) -> RetrievedContext: ...


class NamespaceStatusReader(Protocol):
    async def is_purging(self, namespace_id: uuid.UUID) -> bool: ...


@dataclass(frozen=True, slots=True)
class PipelineContext:
    namespace_id: uuid.UUID
    job_id: uuid.UUID
    gateway: ModelGateway
    retrieval: RetrievalPort
    recorder: UsageRecorder
    logger: BoundLogger
    namespace_status: NamespaceStatusReader

    async def checkpoint(self) -> None:
        """Call at step boundaries. Raises ``JobCancelled`` when the namespace is purging (D17)."""
        if await self.namespace_status.is_purging(self.namespace_id):
            raise JobCancelled


@dataclass(frozen=True, slots=True)
class PipelineRegistration[I: BaseModel, O: BaseModel]:
    """What a pipeline exposes: name, schemas, ``run`` and an optional ``prevalidate`` (A7).

    ``prevalidate`` runs on ``POST /jobs`` for cheap checks and raises a domain error that
    maps to ``422 invalid_job_input``.
    """

    name: str
    input_schema: type[I]
    output_schema: type[O]
    run: Callable[[PipelineContext, I], Awaitable[O]]
    prevalidate: Callable[[PipelineContext, I], Awaitable[None]] | None = None
