"""Integration harness: pgvector Postgres via testcontainers.

The container is bootstrapped with ``deploy/sql/bootstrap_roles.sql`` (roles
``qumind_owner`` / ``qumind_app``), migrated to head as the owner, and tests connect as the
non-owner ``qumind_app`` so RLS applies.
"""

import subprocess
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from pydantic import SecretStr
from sqlalchemy import text
from testcontainers.community.postgres import PostgresContainer

from qumind.core.db.engine import create_engine
from qumind.core.db.session import Database

ROOT = Path(__file__).resolve().parents[2]
IMAGE = "pgvector/pgvector:0.8.1-pg17"
DB_NAME = "qumind"
SUPERUSER = "postgres"
SUPERUSER_PASSWORD = "test_superuser"  # noqa: S105  # throwaway container credential
OWNER_PASSWORD = "test_owner"  # noqa: S105
APP_PASSWORD = "test_app"  # noqa: S105


@dataclass(frozen=True, slots=True)
class DbUrls:
    superuser: str
    owner: str
    app: str


def _url(user: str, password: str, host: str, port: str) -> str:
    return f"postgresql+asyncpg://{user}:{password}@{host}:{port}/{DB_NAME}"


def _bootstrap_roles(container: PostgresContainer) -> None:
    result = container.exec(
        [
            "env",
            f"QUMIND_DB_OWNER_PASSWORD={OWNER_PASSWORD}",
            f"QUMIND_DB_APP_PASSWORD={APP_PASSWORD}",
            "psql",
            "-v",
            "ON_ERROR_STOP=1",
            "-U",
            SUPERUSER,
            "-d",
            DB_NAME,
            "-f",
            "/tmp/bootstrap_roles.sql",  # noqa: S108  # path inside the container
        ]
    )
    if result.exit_code != 0:
        raise RuntimeError(result.output.decode())


def _copy_bootstrap(container: PostgresContainer) -> None:
    container_id = container.get_wrapped_container().id
    subprocess.run(  # noqa: S603
        [  # noqa: S607
            "docker",
            "cp",
            str(ROOT / "deploy/sql/bootstrap_roles.sql"),
            f"{container_id}:/tmp/bootstrap_roles.sql",
        ],
        check=True,
    )


def alembic_head() -> str:
    """Current head revision id, derived from the migration scripts."""
    head = ScriptDirectory.from_config(Config(str(ROOT / "alembic.ini"))).get_current_head()
    if head is None:
        raise RuntimeError("no alembic head revision found")
    return head


def upgrade_head(owner_url: str) -> None:
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.attributes["database_url"] = owner_url
    command.upgrade(cfg, "head")


def downgrade_base(owner_url: str, target: str = "base") -> None:
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.attributes["database_url"] = owner_url
    command.downgrade(cfg, target)


@pytest.fixture(scope="session")
def postgres_container() -> Iterator[PostgresContainer]:
    container = PostgresContainer(
        IMAGE, username=SUPERUSER, password=SUPERUSER_PASSWORD, dbname=DB_NAME
    )
    with container:
        _copy_bootstrap(container)
        _bootstrap_roles(container)
        yield container


@pytest.fixture(scope="session")
def db_urls(postgres_container: PostgresContainer) -> DbUrls:
    host = postgres_container.get_container_host_ip()
    port = str(postgres_container.get_exposed_port(5432))
    return DbUrls(
        superuser=_url(SUPERUSER, SUPERUSER_PASSWORD, host, port),
        owner=_url("qumind_owner", OWNER_PASSWORD, host, port),
        app=_url("qumind_app", APP_PASSWORD, host, port),
    )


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
