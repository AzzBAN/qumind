"""Integration harness: pgvector Postgres via testcontainers.

The container is bootstrapped with ``deploy/sql/bootstrap_roles.sql`` (roles
``qumind_owner`` / ``qumind_app``), migrated to head as the owner, and tests connect as the
non-owner ``qumind_app`` so RLS applies.
"""

from collections.abc import AsyncIterator, Iterator

import pytest
from arq.connections import ArqRedis
from pydantic import SecretStr
from sqlalchemy import text
from testcontainers.community.postgres import PostgresContainer
from testcontainers.community.redis import RedisContainer

from qumind.core.db.engine import create_engine
from qumind.core.db.session import Database
from qumind.core.jobs.arq_queue import ArqTaskQueue, create_arq_pool
from tests.support.postgres import (
    DbUrls,
    db_urls_for,
    new_postgres_container,
    prepare_container,
    upgrade_head,
)

REDIS_IMAGE = "redis:7-alpine"
REDIS_PORT = 6379


@pytest.fixture(scope="session")
def postgres_container() -> Iterator[PostgresContainer]:
    with new_postgres_container() as container:
        prepare_container(container)
        yield container


@pytest.fixture(scope="session")
def db_urls(postgres_container: PostgresContainer) -> DbUrls:
    return db_urls_for(postgres_container)


@pytest.fixture(scope="session")
def migrated_db(db_urls: DbUrls) -> DbUrls:
    """Run ``alembic upgrade head`` as qumind_owner (sync fixture: alembic owns its loop)."""
    upgrade_head(db_urls.owner)
    return db_urls


@pytest.fixture
async def app_db(migrated_db: DbUrls) -> AsyncIterator[Database]:
    """A Database connected as the non-owner runtime role."""
    db = Database(create_engine(SecretStr(migrated_db.app), pool_size=2))
    try:
        yield db
    finally:
        await db.dispose()


@pytest.fixture
async def admin_db(migrated_db: DbUrls) -> AsyncIterator[Database]:
    """A Database connected as the privileged owner role (what the worker's purge uses)."""
    db = Database(create_engine(SecretStr(migrated_db.owner), pool_size=3))
    try:
        yield db
    finally:
        await db.dispose()


_APP_TABLES_SQL = text(
    "SELECT quote_ident(schemaname) || '.' || quote_ident(tablename) FROM pg_tables "
    "WHERE schemaname = 'public' AND tablename <> 'alembic_version'"
)


@pytest.fixture(autouse=True)
async def _clean_tables(migrated_db: DbUrls) -> AsyncIterator[None]:
    """After each test, TRUNCATE every app table as owner (list derived from the DB)."""
    yield
    engine = create_engine(SecretStr(migrated_db.owner), pool_size=1)
    try:
        async with engine.begin() as conn:
            tables = (await conn.execute(_APP_TABLES_SQL)).scalars().all()
            if tables:
                # Names come from pg_tables and are quote_ident-ed.
                sql = f"TRUNCATE {', '.join(tables)} RESTART IDENTITY CASCADE"
                await conn.execute(text(sql))
    finally:
        await engine.dispose()


@pytest.fixture(scope="session")
def redis_url() -> Iterator[str]:
    with RedisContainer(REDIS_IMAGE) as container:
        host = container.get_container_host_ip()
        yield f"redis://{host}:{container.get_exposed_port(REDIS_PORT)}/0"


@pytest.fixture
async def arq_pool(redis_url: str) -> AsyncIterator[ArqRedis]:
    """A real arq pool on the test Redis, flushed around each test."""
    pool = create_arq_pool(redis_url)
    await pool.flushall()
    try:
        yield pool
    finally:
        await pool.flushall()
        await pool.aclose()


@pytest.fixture
def queue(arq_pool: ArqRedis) -> ArqTaskQueue:
    return ArqTaskQueue(arq_pool)
