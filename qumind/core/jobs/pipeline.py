"""Pipeline contract (plan B11, A7; spec §6.7, D17).

A pipeline is one ``PipelineRegistration`` that ``core.jobs`` discovers by entry point. The
contract names no ORM session: retrieval, the chunk read, collection lookup and the namespace
status check are Protocols that the worker implements over a session of its own. ``core.jobs``
knows nothing about what a pipeline does.
"""

import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel
from structlog.stdlib import BoundLogger

from qumind.core.config import ModelRole
from qumind.core.jobs.errors import JobCancelled
from qumind.core.llm.gateway import ModelGateway
from qumind.core.llm.usage import UsageRecorder
from qumind.core.retrieval.budget import TokenBudget
from qumind.core.retrieval.schemas import (
    ChunksByIds,
    RetrievalScope,
    RetrievedContext,
    UsableTopics,
)

__all__ = [
    "ChunkReadPort",
    "CollectionPort",
    "NamespaceStatusReader",
    "PipelineContext",
    "PipelineRegistration",
    "RetrievalPort",
]


class RetrievalPort(Protocol):
    """Retrieval as a pipeline sees it: strategies only, scoped by ``RetrievalScope``.

    Every strategy raises ``ContentNotReady`` when no document in the scope's collections is
    indexed, and returns at most ``budget`` tokens; nothing is truncated.
    """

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

    async def full_scope(self, scope: RetrievalScope, budget: TokenBudget) -> RetrievedContext:
        """Every served chunk in scope; ``ScopeTooLarge`` when that exceeds ``budget``."""
        ...

    async def coverage(
        self,
        scope: RetrievalScope,
        budget: TokenBudget,
        *,
        recent_topic_ids: Sequence[uuid.UUID] = (),
        max_groups: int | None = None,
    ) -> RetrievedContext:
        """``coverage`` even when the whole scope would fit ``budget``."""
        ...

    async def targeted(
        self, scope: RetrievalScope, topic_ids: Sequence[uuid.UUID], budget: TokenBudget
    ) -> RetrievedContext: ...

    async def usable_topics(
        self, scope: RetrievalScope, topic_ids: Sequence[uuid.UUID]
    ) -> UsableTopics:
        """Which ``topic_ids`` ``targeted`` would use. One resolve query: no chunks, no model."""
        ...


class ChunkReadPort(Protocol):
    """Chunks by ID inside the job's namespace, allow-list and served version (spec §6.8, D35)."""

    async def by_ids(self, scope: RetrievalScope, chunk_ids: Sequence[uuid.UUID]) -> ChunksByIds:
        """Requested order, duplicates once. An ID that is unknown, in another namespace,
        outside the allow-list, stale, or embedded with another model is only in ``missing``;
        the caller picks the error (``chunk_not_found`` at submission, ``chunks_unavailable``
        at run time)."""
        ...


class CollectionPort(Protocol):
    """Collection external keys to ids, inside the job's own namespace (plan B28)."""

    async def ids_for_keys(self, keys: Sequence[str]) -> tuple[uuid.UUID, ...]:
        """IDs in input order, duplicates removed. Raises ``CollectionKeysNotFound`` on any miss
        and ``CollectionKeysEmpty`` (422 ``invalid_job_input``) for an empty ``keys``."""
        ...

    async def ids_by_key(self, keys: Sequence[str]) -> Mapping[str, uuid.UUID]:
        """Each distinct key paired with its own ID (same errors as ``ids_for_keys``). Use it
        when the pairing matters: it does not depend on any ordering."""
        ...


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
    collections: CollectionPort
    chunks: ChunkReadPort
    embedding_model: str

    def scope(
        self, collection_ids: Sequence[uuid.UUID], path_prefix: Sequence[str] = ()
    ) -> RetrievalScope:
        """A scope stamped with this job's namespace and the active embedding model (B29)."""
        return RetrievalScope(
            namespace_id=self.namespace_id,
            collection_ids=tuple(collection_ids),
            embedding_model=self.embedding_model,
            path_prefix=tuple(path_prefix),
        )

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
    required_roles: frozenset[ModelRole] = frozenset()
