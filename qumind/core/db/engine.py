"""Async engine factories. The URL always comes from ``Settings`` (never hardcoded)."""

from typing import Any

from pydantic import SecretStr
from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.pool import ConnectionPoolEntry, PoolResetState

from qumind.core.config import Settings

DEFAULT_POOL_SIZE = 10
DEFAULT_MAX_OVERFLOW = 10


def _reset_session_state(
    dbapi_connection: Any,  # noqa: ANN401  # SQLAlchemy's untyped DBAPI adapter
    _record: ConnectionPoolEntry,
    reset_state: PoolResetState,
) -> None:
    """Clear session-level GUCs (e.g. a non-local ``SET app.*``) when a connection is returned.

    SQLAlchemy only rolls back on return, and a committed session ``SET`` survives that, so RLS
    context could bleed to the next user of the pooled connection. The rollback comes first
    because ``RESET ALL`` is transactional. ``RESET ALL`` (not ``DISCARD ALL``) keeps asyncpg's
    prepared-statement cache valid.
    """
    if reset_state.terminate_only:
        return
    dbapi_connection.rollback()
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("RESET ALL")
    finally:
        cursor.close()
    dbapi_connection.commit()


def create_engine(url: SecretStr, *, pool_size: int = DEFAULT_POOL_SIZE) -> AsyncEngine:
    """Create an async engine for ``url`` (a ``postgresql+asyncpg://`` URL)."""
    engine = create_async_engine(
        url.get_secret_value(),
        pool_size=pool_size,
        max_overflow=DEFAULT_MAX_OVERFLOW,
        pool_pre_ping=True,
        # Keep bound parameters (chunk text, vector literals) out of exception strings.
        hide_parameters=True,
    )
    event.listen(engine.sync_engine.pool, "reset", _reset_session_state)
    return engine


def create_app_engine(settings: Settings) -> AsyncEngine:
    """Engine for the runtime role (``qumind_app``, non-owner, RLS applies)."""
    return create_engine(settings.database_url)


def create_admin_engine(settings: Settings) -> AsyncEngine:
    """Engine for the privileged role. Only for migrations, purge, and admin CLI writes."""
    return create_engine(settings.admin_database_url, pool_size=2)
