"""Unit of work: one transaction with its RLS context set before any query.

Repos receive the yielded session and never open or commit transactions themselves.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from qumind.core.db.rls import RlsContext, apply_rls_context


class Database:
    """Owns the session factory for one engine."""

    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine
        self._sessions = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    @property
    def engine(self) -> AsyncEngine:
        return self._engine

    @asynccontextmanager
    async def unit_of_work(self, context: RlsContext) -> AsyncIterator[AsyncSession]:
        """Open a transaction, set the RLS context, yield the session.

        Commits on normal exit and rolls back on any exception. The context is
        transaction-local, so it cannot leak to the next user of a pooled connection.
        """
        async with self._sessions() as session, session.begin():
            await apply_rls_context(session, context)
            yield session

    async def dispose(self) -> None:
        await self._engine.dispose()
