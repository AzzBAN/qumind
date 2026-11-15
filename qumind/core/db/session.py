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

    @asynccontextmanager
    async def control_plane_session(self) -> AsyncIterator[AsyncSession]:
        """Open a transaction that sets NO ``app.*`` variables.

        May only be used for non-RLS control-plane reads (``client_app`` / ``api_key``), e.g.
        resolving an API key before any client app or namespace id is known. Namespaced
        tables fail closed here (RLS matches nothing). Same commit/rollback semantics as
        ``unit_of_work``; the transaction is owned by this context manager.
        """
        async with self._sessions() as session, session.begin():
            yield session

    async def dispose(self) -> None:
        await self._engine.dispose()
