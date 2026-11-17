"""Async Alembic environment. Runs as the privileged owner role.

URL resolution: ``config.attributes["database_url"]`` (programmatic override, used by tests)
else ``Settings().admin_database_url``. Nothing is hardcoded.
"""

import asyncio

from alembic import context
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

from qumind.core.config import Settings
from qumind.core.db.base import Base
from qumind.core.db.models_registry import import_all_models

import_all_models()  # populate Base.metadata with every registered model

config = context.config
target_metadata = Base.metadata


def _database_url() -> str:
    override = config.attributes.get("database_url")
    if isinstance(override, str):
        return override
    admin_url = Settings().admin_database_url
    if admin_url is None:
        msg = "QUMIND_ADMIN_DATABASE_URL is required to run migrations but is not set"
        raise RuntimeError(msg)
    return admin_url.get_secret_value()


def _run_migrations(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


async def _run_online() -> None:
    engine = create_async_engine(_database_url())
    try:
        async with engine.connect() as connection:
            await connection.run_sync(_run_migrations)
    finally:
        await engine.dispose()


def _run_offline() -> None:
    context.configure(url=_database_url(), target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


if context.is_offline_mode():
    _run_offline()
else:
    asyncio.run(_run_online())
