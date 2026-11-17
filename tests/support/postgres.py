"""Shared testcontainer Postgres + pgvector bootstrap, used by integration tests and evals.

Public helpers only: copy ``deploy/sql/bootstrap_roles.sql`` into a container, create the
``qumind_owner`` / ``qumind_app`` roles, build connection URLs, and run alembic. The pytest
fixtures live in ``tests/integration/conftest.py``; ``evals/database.py`` reuses these directly.
"""

import subprocess
from dataclasses import dataclass
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from testcontainers.community.postgres import PostgresContainer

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


def build_url(user: str, password: str, host: str, port: str) -> str:
    return f"postgresql+asyncpg://{user}:{password}@{host}:{port}/{DB_NAME}"


def new_postgres_container() -> PostgresContainer:
    return PostgresContainer(IMAGE, username=SUPERUSER, password=SUPERUSER_PASSWORD, dbname=DB_NAME)


def bootstrap_roles(container: PostgresContainer) -> None:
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


def copy_bootstrap(container: PostgresContainer) -> None:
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


def prepare_container(container: PostgresContainer) -> None:
    """Copy the bootstrap script in and create the owner/app roles."""
    copy_bootstrap(container)
    bootstrap_roles(container)


def db_urls_for(container: PostgresContainer) -> DbUrls:
    host = container.get_container_host_ip()
    port = str(container.get_exposed_port(5432))
    return DbUrls(
        superuser=build_url(SUPERUSER, SUPERUSER_PASSWORD, host, port),
        owner=build_url("qumind_owner", OWNER_PASSWORD, host, port),
        app=build_url("qumind_app", APP_PASSWORD, host, port),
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
