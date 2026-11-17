"""The purge task through the real arq worker, Redis, and Postgres (plan P1-44)."""

import pytest

from qumind.core.config import PurgeSettings
from qumind.core.db.session import Database
from qumind.core.documents.namespace_files import NamespaceFileRemover
from qumind.core.jobs.arq_queue import ArqTaskQueue
from qumind.core.jobs.handlers import TaskHandlers
from qumind.core.jobs.tasks import RetryDelays
from qumind.core.tenancy.purge import PurgeService
from qumind.core.tenancy.tasks import PURGE_NAMESPACE_TASK, purge_args, purge_job_id
from tests.fakes.file_store import FakeFileStore
from tests.integration.jobs.harness import Unused, run_burst
from tests.integration.seeding import (
    owner_engine,
    seed_client_app,
    seed_namespace,
    set_namespace_status,
)
from tests.integration.tenancy.purge_rig import count_all, namespace_exists, seed_every_table
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration


async def test_purge_task_deletes_the_namespace_and_frees_its_queue_id(
    migrated_db: DbUrls, admin_db: Database, queue: ArqTaskQueue, redis_url: str
) -> None:
    files = FakeFileStore()
    async with owner_engine(migrated_db) as eng:
        app = await seed_client_app(eng, "w")
        ns = await seed_namespace(eng, app, "doomed")
        await set_namespace_status(eng, app, ns, "purging")
    await seed_every_table(migrated_db, app, ns, files)
    handlers = TaskHandlers(
        indexing=Unused(),
        fetches=Unused(),
        cleanup=Unused(),
        jobs=Unused(),
        sweeper=Unused(),
        max_attempts=3,
        retry_delays=RetryDelays(base_s=0.0, max_s=0.0, jitter=lambda _: 0.0),
        purges=PurgeService(
            db=admin_db,
            files=NamespaceFileRemover(files),
            settings=PurgeSettings(),
            job_timeout_s=900.0,
            lease_grace_s=60.0,
        ),
    )
    accepted = await queue.enqueue(
        PURGE_NAMESPACE_TASK, purge_args(app, ns), job_id=purge_job_id(ns)
    )

    await run_burst(redis_url, handlers)

    assert accepted
    assert set((await count_all(migrated_db, ns)).values()) == {0}
    assert not await namespace_exists(migrated_db, app, ns)
    assert files.objects == {}
    assert await queue.enqueue(PURGE_NAMESPACE_TASK, {}, job_id=purge_job_id(ns))  # id is free
