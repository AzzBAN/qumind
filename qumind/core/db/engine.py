"""Async engine factories. The URL always comes from ``Settings`` (never hardcoded)."""

from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from qumind.core.config import Settings

DEFAULT_POOL_SIZE = 10
DEFAULT_MAX_OVERFLOW = 10


def create_engine(url: SecretStr, *, pool_size: int = DEFAULT_POOL_SIZE) -> AsyncEngine:
    """Create an async engine for ``url`` (a ``postgresql+asyncpg://`` URL)."""
    return create_async_engine(
        url.get_secret_value(),
        pool_size=pool_size,
        max_overflow=DEFAULT_MAX_OVERFLOW,
        pool_pre_ping=True,
    )


def create_app_engine(settings: Settings) -> AsyncEngine:
    """Engine for the runtime role (``qumind_app``, non-owner, RLS applies)."""
    return create_engine(settings.database_url)


def create_admin_engine(settings: Settings) -> AsyncEngine:
    """Engine for the privileged role. Only for migrations, purge, and admin CLI writes."""
    return create_engine(settings.admin_database_url, pool_size=2)
