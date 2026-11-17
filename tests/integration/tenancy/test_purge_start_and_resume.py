"""Starting a purge (API side) and the resume scan (worker side), against a real database."""

import uuid
from collections.abc import Mapping
from contextlib import AbstractAsyncContextManager

import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession
from structlog.testing import capture_logs

from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.errors import QueueUnavailable
from qumind.core.jobs.queue import InMemoryTaskQueue
from qumind.core.tenancy.commands import NamespaceCommands
from qumind.core.tenancy.errors import NamespaceNotFound
from qumind.core.tenancy.purge import PurgeResumeScan
from qumind.core.tenancy.tasks import PURGE_NAMESPACE_TASK, purge_args, purge_job_id
from tests.integration.seeding import (
    owner_engine,
    seed_client_app,
    seed_namespace,
    set_namespace_status,
)
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration


class _DownQueue:
    async def enqueue(
        self, name: str, args: Mapping[str, str], *, job_id: str | None = None
    ) -> bool:
        raise QueueUnavailable


async def _status(app_db: Database, app: uuid.UUID, ns: uuid.UUID) -> str | None:
    async with app_db.unit_of_work(RlsContext(client_app_id=app)) as session:
        row = await session.execute(text("SELECT status FROM namespace WHERE id = :i"), {"i": ns})
        return row.scalar_one_or_none()


@pytest.fixture
async def apps(migrated_db: DbUrls) -> tuple[uuid.UUID, uuid.UUID]:
    async with owner_engine(migrated_db) as eng:
        return await seed_client_app(eng, "a"), await seed_client_app(eng, "b")


async def test_purge_marks_purging_and_enqueues_one_deduplicated_task(
    migrated_db: DbUrls, app_db: Database, apps: tuple[uuid.UUID, uuid.UUID]
) -> None:
    app, _ = apps
    async with owner_engine(migrated_db) as eng:
        ns = await seed_namespace(eng, app, "doomed")
    queue = InMemoryTaskQueue()

    await NamespaceCommands(app_db, queue=queue).purge(app, "doomed")

    assert await _status(app_db, app, ns) == "purging"
    task = queue.pending[0]
    assert (task.name, task.job_id) == (PURGE_NAMESPACE_TASK, purge_job_id(ns))
    assert task.args == purge_args(app, ns)


async def test_purge_is_allowed_on_a_frozen_namespace(
    migrated_db: DbUrls, app_db: Database, apps: tuple[uuid.UUID, uuid.UUID]
) -> None:
    app, _ = apps
    async with owner_engine(migrated_db) as eng:
        ns = await seed_namespace(eng, app, "frozen")
        await set_namespace_status(eng, app, ns, "frozen")

    await NamespaceCommands(app_db, queue=InMemoryTaskQueue()).purge(app, "frozen")

    assert await _status(app_db, app, ns) == "purging"


async def test_purge_twice_or_unknown_or_foreign_namespace_is_not_found(
    migrated_db: DbUrls, app_db: Database, apps: tuple[uuid.UUID, uuid.UUID]
) -> None:
    app_a, app_b = apps
    async with owner_engine(migrated_db) as eng:
        ns = await seed_namespace(eng, app_a, "mine")
    commands = NamespaceCommands(app_db, queue=InMemoryTaskQueue())
    await commands.purge(app_a, "mine")

    with pytest.raises(NamespaceNotFound):
        await commands.purge(app_a, "mine")  # already purging
    with pytest.raises(NamespaceNotFound):
        await commands.purge(app_a, "nope")
    with pytest.raises(NamespaceNotFound):
        await commands.purge(app_b, "mine")  # another client app's key

    assert await _status(app_db, app_a, ns) == "purging"


async def test_foreign_client_app_cannot_purge_a_namespace(
    migrated_db: DbUrls, app_db: Database, apps: tuple[uuid.UUID, uuid.UUID]
) -> None:
    app_a, app_b = apps
    async with owner_engine(migrated_db) as eng:
        ns = await seed_namespace(eng, app_a, "private")
    queue = InMemoryTaskQueue()

    with pytest.raises(NamespaceNotFound):
        await NamespaceCommands(app_db, queue=queue).purge(app_b, "private")

    assert await _status(app_db, app_a, ns) == "active"
    assert queue.pending == ()


async def test_purge_survives_an_unavailable_queue(
    migrated_db: DbUrls, app_db: Database, apps: tuple[uuid.UUID, uuid.UUID]
) -> None:
    app, _ = apps
    async with owner_engine(migrated_db) as eng:
        ns = await seed_namespace(eng, app, "late")

    await NamespaceCommands(app_db, queue=_DownQueue()).purge(app, "late")

    assert await _status(app_db, app, ns) == "purging"  # the resume scan picks it up


async def test_resume_scan_enqueues_every_purging_namespace_of_every_client_app(
    migrated_db: DbUrls, app_db: Database, apps: tuple[uuid.UUID, uuid.UUID]
) -> None:
    app_a, app_b = apps
    async with owner_engine(migrated_db) as eng:
        a_purging = await seed_namespace(eng, app_a, "p")
        await seed_namespace(eng, app_a, "active")
        b_purging = await seed_namespace(eng, app_b, "p")
        await set_namespace_status(eng, app_a, a_purging, "purging")
        await set_namespace_status(eng, app_b, b_purging, "purging")
    queue = InMemoryTaskQueue()

    resumed = await PurgeResumeScan(app_db, queue).resume_purges()

    assert resumed == 2
    assert {(t.job_id, tuple(sorted(t.args.items()))) for t in queue.pending} == {
        (purge_job_id(a_purging), tuple(sorted(purge_args(app_a, a_purging).items()))),
        (purge_job_id(b_purging), tuple(sorted(purge_args(app_b, b_purging).items()))),
    }


async def test_resume_scan_tolerates_an_unavailable_queue(
    migrated_db: DbUrls, app_db: Database, apps: tuple[uuid.UUID, uuid.UUID]
) -> None:
    app_a, _ = apps
    async with owner_engine(migrated_db) as eng:
        ns = await seed_namespace(eng, app_a, "p")
        await set_namespace_status(eng, app_a, ns, "purging")

    resumed = await PurgeResumeScan(app_db, _DownQueue()).resume_purges()

    assert resumed == 0


class _FailingFor:
    """A ``Database`` stand-in whose client-app context fails for one client app."""

    def __init__(self, db: Database, bad_client_app: uuid.UUID) -> None:
        self._db = db
        self._bad = bad_client_app

    def unit_of_work(self, context: RlsContext) -> AbstractAsyncContextManager[AsyncSession]:
        if context.client_app_id == self._bad:
            raise OperationalError("SELECT", {}, Exception("boom"))
        return self._db.unit_of_work(context)

    def control_plane_session(self) -> AbstractAsyncContextManager[AsyncSession]:
        return self._db.control_plane_session()


async def test_resume_scan_continues_after_one_client_apps_scan_fails(
    migrated_db: DbUrls, app_db: Database, apps: tuple[uuid.UUID, uuid.UUID]
) -> None:
    app_a, app_b = apps
    async with owner_engine(migrated_db) as eng:
        a_ns = await seed_namespace(eng, app_a, "p")
        b_ns = await seed_namespace(eng, app_b, "p")
        await set_namespace_status(eng, app_a, a_ns, "purging")
        await set_namespace_status(eng, app_b, b_ns, "purging")
    queue = InMemoryTaskQueue()

    with capture_logs() as logs:
        resumed = await PurgeResumeScan(_FailingFor(app_db, app_a), queue).resume_purges()

    assert resumed == 1
    assert [t.job_id for t in queue.pending] == [purge_job_id(b_ns)]
    assert any(e["event"] == "purge_resume_scan_failed" for e in logs)
