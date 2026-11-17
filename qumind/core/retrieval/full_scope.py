"""``full_scope``: every served chunk in scope, in path order (spec §6.6).

Used when the whole scope fits the token budget; otherwise ``ScopeTooLarge`` tells the planner
to use ``coverage``. The budget is checked on stored token counts *before* any text is loaded.
"""

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.documents.errors import CollectionNotFound
from qumind.core.retrieval.budget import TokenBudget
from qumind.core.retrieval.errors import ScopeTooLarge
from qumind.core.retrieval.repo import RetrievalRepo
from qumind.core.retrieval.schemas import (
    RetrievalMetadata,
    RetrievalScope,
    RetrievedChunk,
    RetrievedContext,
)

__all__ = ["FullScopeRetriever"]


class FullScopeRetriever:
    def __init__(self, repo: RetrievalRepo | None = None) -> None:
        self._repo = repo or RetrievalRepo()

    async def retrieve(
        self, session: AsyncSession, scope: RetrievalScope, budget: TokenBudget
    ) -> RetrievedContext:
        """All chunks in ``scope``, or ``CollectionNotFound`` / ``ScopeTooLarge``.

        Order: collections as listed in ``scope.collection_ids``, then each document's path
        segments by ``sort_order`` (then key), then document key, then chunk ordinal.
        """
        found = await self._repo.count_collections(
            session, scope.namespace_id, scope.collection_ids
        )
        if found != len(scope.collection_ids):
            raise CollectionNotFound
        totals = await self._repo.served_totals(session, scope)
        if not budget.fits(totals.token_count):
            raise ScopeTooLarge(total_tokens=totals.token_count, budget_tokens=budget.max_tokens)
        rows = await self._repo.list_served(session, scope)
        position = {cid: i for i, cid in enumerate(scope.collection_ids)}
        rows.sort(key=lambda row: _order_key(position, *row))
        chunks = tuple(chunk for chunk, _ in rows)
        total = sum(chunk.token_count for chunk in chunks)
        if not budget.fits(total):  # content changed between the two reads
            raise ScopeTooLarge(total_tokens=total, budget_tokens=budget.max_tokens)
        return RetrievedContext(
            chunks=chunks,
            metadata=RetrievalMetadata(
                strategy="full_scope", chunk_count=len(chunks), token_count=total
            ),
        )


def _order_key(
    position: dict[Any, int], chunk: RetrievedChunk, path: list[dict[str, Any]]
) -> tuple[int, tuple[tuple[int, str], ...], str, int]:
    segments = tuple((int(s.get("sort_order", 0)), str(s.get("key", ""))) for s in path)
    return (position[chunk.collection_id], segments, chunk.document_key, chunk.ordinal)
