"""The database an eval run indexes into: a throwaway Postgres + pgvector, never a real one.

``ephemeral_postgres`` starts the same container the integration tests use (testcontainers,
a dev dependency), bootstraps the ``qumind_owner`` / ``qumind_app`` roles, and migrates to
head, reusing the helpers in ``tests.support.postgres`` so the two never drift. It needs
a running Docker daemon; without one the runner exits with status 2 and says so. Tests pass
their own provider (an already-migrated database) through ``SuiteContext.database``.
"""

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass

from evals.errors import EvalError


@dataclass(frozen=True, slots=True)
class EvalDatabaseUrls:
    app: str  # the non-owner runtime role, so RLS applies
    owner: str  # the privileged role (admin CLI work, purge)


type DatabaseProvider = Callable[[], AbstractAsyncContextManager[EvalDatabaseUrls]]


@asynccontextmanager
async def ephemeral_postgres() -> AsyncIterator[EvalDatabaseUrls]:
    # Imported here: test tooling loads only when an eval actually needs a database.
    from docker.errors import DockerException  # type: ignore[import-untyped]  # no stubs

    from tests.support import postgres as harness

    container = harness.new_postgres_container()
    try:
        await asyncio.to_thread(container.start)
    except DockerException as error:
        raise EvalError(f"retrieval evals need a running Docker daemon: {error}") from error
    try:
        await asyncio.to_thread(harness.prepare_container, container)
        urls = harness.db_urls_for(container)
        owner, app = urls.owner, urls.app
        # Alembic runs its own event loop (migrations/env.py), so it gets a thread.
        await asyncio.to_thread(harness.upgrade_head, owner)
        yield EvalDatabaseUrls(app=app, owner=owner)
    finally:
        await asyncio.to_thread(container.stop)
