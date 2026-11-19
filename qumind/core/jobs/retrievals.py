"""The sync retrieval use case behind ``POST /v1/namespaces/{ns}/retrievals`` (option B, P1).

It resolves ``client_app -> namespace``, then runs one retrieval strategy through the same
ports a pipeline uses (``PipelineContext``) and adds what the client needs: the collection key
and the canonical topic IDs of every chunk (read from the database in one chunk read, D35).
It makes no model call. A chunk that a re-index removed between the two reads triggers one
retry; if it is still missing it is dropped and counted in a warning, as a stale chunk looks
missing everywhere else. Frozen namespaces can be read; a purging one is ``NamespaceNotFound``.
"""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal, Protocol

from qumind.core.config.operations import RetrievalSettings
from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.jobs.errors import (
    CollectionKeysEmpty,
    CollectionKeysNotFound,
    InvalidRetrievalRequest,
)
from qumind.core.jobs.pipeline import PipelineContext
from qumind.core.retrieval.budget import TokenBudget
from qumind.core.retrieval.errors import NoUsableTopics, ScopeTooLarge
from qumind.core.retrieval.schemas import (
    ChunksByIds,
    RetrievalScope,
    RetrievedContext,
    ServedChunk,
    StrategyName,
)
from qumind.core.tenancy.service import NamespaceService

__all__ = ["ResultChunk", "RetrievalOperations", "RetrievalQuery", "RetrievalResult"]

type RequestedStrategy = Literal["auto", "full_scope", "coverage", "targeted"]

SCOPE_TOO_LARGE_REASON: Final = "scope_too_large"
BUDGET_TOO_LARGE_REASON: Final = "token_budget_too_large"
TOO_MANY_COLLECTION_KEYS_REASON: Final = "too_many_collection_keys"
FIELD_NOT_ALLOWED_REASON: Final = "field_not_allowed"
TOPIC_IDS_REQUIRED_REASON: Final = "topic_ids_required"
_READ_ATTEMPTS: Final = 2  # one try plus one retry when a chunk is missing between the reads


class ContextSource(Protocol):
    """Satisfied by ``PipelineContextFactory`` (its prevalidate context makes no model call)."""

    def for_prevalidate(self, namespace_id: uuid.UUID) -> PipelineContext: ...


@dataclass(frozen=True, slots=True)
class RetrievalQuery:
    collection_keys: Sequence[str]
    strategy: RequestedStrategy
    token_budget: int | None = None  # None: the configured maximum
    path_prefix: Sequence[str] = ()
    topic_ids: Sequence[uuid.UUID] = ()
    recent_topic_ids: Sequence[uuid.UUID] = ()
    max_groups: int | None = None


@dataclass(frozen=True, slots=True)
class ResultChunk:
    chunk_id: uuid.UUID
    collection_key: str
    document_key: str
    ordinal: int
    heading_trail: tuple[str, ...]
    path_keys: tuple[str, ...]
    token_count: int
    topic_ids: tuple[uuid.UUID, ...]
    text: str


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    strategy_used: StrategyName
    embedding_model: str
    chunks: tuple[ResultChunk, ...]
    dropped_topic_ids: tuple[uuid.UUID, ...]
    uncovered_group_keys: tuple[str, ...]
    total_tokens: int
    budget_tokens: int


class RetrievalOperations:
    def __init__(
        self,
        database: Database,
        contexts: ContextSource,
        limits: RetrievalSettings,
        namespaces: NamespaceService | None = None,
    ) -> None:
        self._database = database
        self._contexts = contexts
        self._limits = limits
        self._namespaces = namespaces or NamespaceService()

    async def retrieve(
        self, client_app_id: uuid.UUID, namespace_key: str, query: RetrievalQuery
    ) -> RetrievalResult:
        async with self._database.unit_of_work(RlsContext(client_app_id=client_app_id)) as session:
            namespace = await self._namespaces.get_by_external_key(
                session, client_app_id, namespace_key
            )
        self._check_request(query)
        ctx = self._contexts.for_prevalidate(namespace.id)
        try:
            return await self._run(ctx, query)
        except ScopeTooLarge as error:
            raise InvalidRetrievalRequest(SCOPE_TOO_LARGE_REASON, data=error.data) from error
        except (NoUsableTopics, CollectionKeysNotFound, CollectionKeysEmpty) as error:
            extra = {k: v for k, v in error.data.items() if k != "reason"}
            raise InvalidRetrievalRequest(str(error.data["reason"]), data=extra) from error

    def _check_request(self, query: RetrievalQuery) -> None:
        if query.token_budget is not None and query.token_budget > self._limits.max_tokens:
            raise InvalidRetrievalRequest(
                BUDGET_TOO_LARGE_REASON, data={"max_token_budget": self._limits.max_tokens}
            )
        if len(query.collection_keys) > self._limits.max_collection_keys:
            raise InvalidRetrievalRequest(
                TOO_MANY_COLLECTION_KEYS_REASON,
                data={"max_collection_keys": self._limits.max_collection_keys},
            )
        if query.strategy == "targeted" and not query.topic_ids:
            raise InvalidRetrievalRequest(TOPIC_IDS_REQUIRED_REASON)
        not_allowed = _fields_not_allowed(query)
        if not_allowed:
            raise InvalidRetrievalRequest(FIELD_NOT_ALLOWED_REASON, data={"fields": not_allowed})

    async def _run(self, ctx: PipelineContext, query: RetrievalQuery) -> RetrievalResult:
        id_by_key = await ctx.collections.ids_by_key(query.collection_keys)
        key_by_id = {collection_id: key for key, collection_id in id_by_key.items()}
        scope = ctx.scope(tuple(id_by_key.values()), query.path_prefix)
        budget = TokenBudget(query.token_budget or self._limits.max_tokens)
        retrieved, served = await self._read(ctx, scope, budget, query)
        by_id = {s.chunk.chunk_id: s for s in served.chunks}
        chunks = tuple(
            _result_chunk(by_id[c.chunk_id], key_by_id[c.collection_id])
            for c in retrieved.chunks
            if c.chunk_id in by_id
        )
        dropped = len(retrieved.chunks) - len(chunks)
        if dropped:
            ctx.logger.warning("retrieval_chunks_dropped", dropped_count=dropped)
        meta = retrieved.metadata
        return RetrievalResult(
            strategy_used=meta.strategy,
            embedding_model=ctx.embedding_model,
            chunks=chunks,
            dropped_topic_ids=meta.dropped_topic_ids,
            uncovered_group_keys=meta.uncovered_group_keys,
            total_tokens=sum(c.token_count for c in chunks),
            budget_tokens=budget.max_tokens,
        )

    async def _read(
        self,
        ctx: PipelineContext,
        scope: RetrievalScope,
        budget: TokenBudget,
        query: RetrievalQuery,
    ) -> tuple[RetrievedContext, ChunksByIds]:
        """Retrieve, then read the chunks. A chunk a re-index removed between the two reads is
        usually back after one more try (the new version is served), so retry exactly once;
        what is still missing is dropped by the caller."""
        for attempt in range(_READ_ATTEMPTS):
            retrieved = await _retrieve(ctx, scope, budget, query)
            served = await ctx.chunks.by_ids(scope, [c.chunk_id for c in retrieved.chunks])
            if not served.missing or attempt == _READ_ATTEMPTS - 1:
                return retrieved, served
        raise AssertionError("unreachable")  # pragma: no cover


def _fields_not_allowed(query: RetrievalQuery) -> list[str]:
    allowed_for_coverage = query.strategy in ("auto", "coverage")
    found: list[str] = []
    if query.topic_ids and query.strategy != "targeted":
        found.append("topic_ids")
    if query.recent_topic_ids and not allowed_for_coverage:
        found.append("recent_topic_ids")
    if query.max_groups is not None and not allowed_for_coverage:
        found.append("max_groups")
    return found


async def _retrieve(
    ctx: PipelineContext, scope: RetrievalScope, budget: TokenBudget, query: RetrievalQuery
) -> RetrievedContext:
    match query.strategy:
        case "auto":
            return await ctx.retrieval.plan(
                scope,
                budget,
                recent_topic_ids=query.recent_topic_ids,
                max_groups=query.max_groups,
            )
        case "full_scope":
            return await ctx.retrieval.full_scope(scope, budget)
        case "coverage":
            return await ctx.retrieval.coverage(
                scope,
                budget,
                recent_topic_ids=query.recent_topic_ids,
                max_groups=query.max_groups,
            )
        case "targeted":
            return await ctx.retrieval.targeted(scope, query.topic_ids, budget)


def _result_chunk(served: ServedChunk, collection_key: str) -> ResultChunk:
    chunk = served.chunk
    return ResultChunk(
        chunk_id=chunk.chunk_id,
        collection_key=collection_key,
        document_key=chunk.document_key,
        ordinal=chunk.ordinal,
        heading_trail=chunk.heading_trail,
        path_keys=chunk.path_keys,
        token_count=chunk.token_count,
        topic_ids=served.topic_ids,
        text=chunk.text,
    )
