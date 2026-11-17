"""Automatic strategy selection for a scope with no query (spec §6.6)."""

import uuid
from collections.abc import Iterable

from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.observability import span
from qumind.core.retrieval.budget import TokenBudget
from qumind.core.retrieval.coverage import CoverageRetriever
from qumind.core.retrieval.errors import ScopeTooLarge
from qumind.core.retrieval.full_scope import FullScopeRetriever
from qumind.core.retrieval.schemas import RetrievalScope, RetrievedContext

__all__ = ["plan_scope_retrieval"]


async def plan_scope_retrieval(
    session: AsyncSession,
    scope: RetrievalScope,
    budget: TokenBudget,
    *,
    recent_topic_ids: Iterable[uuid.UUID] = (),
    max_groups: int | None = None,
    full_scope: FullScopeRetriever | None = None,
    coverage: CoverageRetriever | None = None,
) -> RetrievedContext:
    """``full_scope`` when the whole scope fits ``budget``, otherwise ``coverage``.

    ``recent_topic_ids`` and ``max_groups`` only matter to ``coverage``. The returned
    metadata names the strategy that ran. A collection outside the namespace raises
    ``CollectionNotFound`` from either strategy.
    """
    with span(
        "retrieval.plan", collections=len(scope.collection_ids), budget_tokens=budget.max_tokens
    ):
        try:
            return await (full_scope or FullScopeRetriever()).retrieve(session, scope, budget)
        except ScopeTooLarge:
            return await (coverage or CoverageRetriever()).retrieve(
                session, scope, budget, recent_topic_ids=recent_topic_ids, max_groups=max_groups
            )
