"""Async engine factories. The URL always comes from ``Settings`` (never hardcoded)."""

from typing import Any

from pydantic import SecretStr
from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.pool import ConnectionPoolEntry, PoolResetState

from qumind.core.config import Settings
from qumind.core.errors import ConfigurationError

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


def create_engine(
    url: SecretStr, *, pool_size: int = DEFAULT_POOL_SIZE, application_name: str | None = None
) -> AsyncEngine:
    """Create an async engine for ``url`` (a ``postgresql+asyncpg://`` URL).

    ``application_name`` shows up in ``pg_stat_activity`` and the server log.
    """
    connect_args: dict[str, Any] = {}
    if application_name is not None:
        connect_args["server_settings"] = {"application_name": application_name}
    engine = create_async_engine(
        url.get_secret_value(),
        pool_size=pool_size,
        max_overflow=DEFAULT_MAX_OVERFLOW,
        pool_pre_ping=True,
        # Keep bound parameters (chunk text, vector literals) out of exception strings.
        hide_parameters=True,
        connect_args=connect_args,
    )
    event.listen(engine.sync_engine.pool, "reset", _reset_session_state)
    return engine


def create_app_engine(settings: Settings) -> AsyncEngine:
    """Engine for the runtime role (``qumind_app``, non-owner, RLS applies)."""
    return create_engine(settings.database_url)


def create_admin_engine(
    settings: Settings, *, application_name: str = "qumind-admin"
) -> AsyncEngine:
    """Engine for the privileged role. Only for purge and admin CLI writes (the two callers).

    Raises ``ConfigurationError`` when ``QUMIND_ADMIN_DATABASE_URL`` is unset, so a process
    that needs the role fails at startup rather than at its first privileged query.
    """
    if settings.admin_database_url is None:
        msg = "QUMIND_ADMIN_DATABASE_URL is required for this process but is not set"
        raise ConfigurationError(msg)
    return create_engine(
        settings.admin_database_url, pool_size=2, application_name=application_name
    )
