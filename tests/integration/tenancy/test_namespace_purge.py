"""Namespace purge sequence against a real database as the owner role (spec §6.13, D15, D17)."""

import asyncio
import uuid
from dataclasses import dataclass

import pytest
import structlog
from pydantic import BaseModel, ConfigDict
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from structlog.testing import capture_logs

from qumind.core.config import PurgeSettings
from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.documents.namespace_files import NamespaceFileRemover
from qumind.core.documents.storage import storage_prefix
from qumind.core.jobs.context import DbNamespaceStatus
from qumind.core.jobs.models import JobStatus
from qumind.core.jobs.pipeline import PipelineContext, PipelineRegistration
from qumind.core.jobs.registry import PipelineRegistry
from qumind.core.jobs.runner import JobRunner, RunOutcome
from qumind.core.jobs.service import JobService
from qumind.core.jobs.tasks import RetryDelays
from qumind.core.tenancy.errors import NamespacePurging
from qumind.core.tenancy.purge import PurgeDeferred, PurgeService
from qumind.core.tenancy.service import acquire_write_fence
from tests.fakes.file_store import FakeFileStore
from tests.integration.jobs.harness import Unused
from tests.integration.seeding import (
    owner_engine,
    seed_client_app,
    seed_job,
    seed_namespace,
    set_namespace_status,
)
from tests.integration.tenancy.purge_rig import (
    count_all,
    count_rows,
    namespace_exists,
    seed_every_table,
    set_ns,
    wait_for_lock_waiters,
)
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration

JOB_TIMEOUT_S = 900.0
GRACE_S = 60.0
POLL_S = 7.0
LOCK_TIMEOUT_S = 30.0
SETTINGS = PurgeSettings(poll_s=POLL_S, lock_timeout_s=LOCK_TIMEOUT_S)


@dataclass(frozen=True, slots=True)
class World:
    app: uuid.UUID
    ns_a: uuid.UUID
    ns_b: uuid.UUID


@pytest.fixture
async def world(migrated_db: DbUrls) -> World:
    async with owner_engine(migrated_db) as eng:
        app = await seed_client_app(eng, "purge")
        return World(app, await seed_namespace(eng, app, "a"), await seed_namespace(eng, app, "b"))


@pytest.fixture
def files() -> FakeFileStore:
    return FakeFileStore()


@pytest.fixture
def service(admin_db: Database, files: FakeFileStore) -> PurgeService:
    return PurgeService(
        db=admin_db,
        files=NamespaceFileRemover(files),
        settings=SETTINGS,
        job_timeout_s=JOB_TIMEOUT_S,
        lease_grace_s=GRACE_S,
    )


async def _mark_purging(urls: DbUrls, world: World, ns: uuid.UUID) -> None:
    async with owner_engine(urls) as eng:
        await set_namespace_status(eng, world.app, ns, "purging")


async def _owner_sql(urls: DbUrls, ns: uuid.UUID, sql: str, **params: object) -> None:
    async with owner_engine(urls) as eng, eng.begin() as conn:
        await set_ns(conn, ns)
        await conn.execute(text(sql), params)


async def _job_state(urls: DbUrls, ns: uuid.UUID, job: uuid.UUID) -> str:
    async with owner_engine(urls) as eng, eng.begin() as conn:
        await set_ns(conn, ns)
        row = await conn.execute(text("SELECT status FROM job WHERE id = :j"), {"j": job})
        return str(row.scalar_one())


async def _start_running_job(
    urls: DbUrls, world: World, ns: uuid.UUID, *, age_s: float
) -> uuid.UUID:
    async with owner_engine(urls) as eng:
        job = await seed_job(eng, world.app, ns, status="running")
    await _owner_sql(
        urls,
        ns,
        "UPDATE job SET started_at = now() - make_interval(secs => :age), attempts = 1 "
        "WHERE id = :j",
        age=age_s,
        j=job,
    )
    return job


async def test_purge_deletes_all_rows_and_files(
    migrated_db: DbUrls, world: World, service: PurgeService, files: FakeFileStore
) -> None:
    await seed_every_table(migrated_db, world.app, world.ns_a, files)
    await _mark_purging(migrated_db, world, world.ns_a)

    await service.purge(world.app, world.ns_a)

    assert set((await count_all(migrated_db, world.ns_a)).values()) == {0}
    assert not await namespace_exists(migrated_db, world.app, world.ns_a)
    assert files.objects == {}


async def test_purge_leaves_other_namespaces_untouched(
    migrated_db: DbUrls, world: World, service: PurgeService, files: FakeFileStore
) -> None:
    await seed_every_table(migrated_db, world.app, world.ns_a, files)
    await seed_every_table(migrated_db, world.app, world.ns_b, files)
    before = await count_all(migrated_db, world.ns_b)
    await _mark_purging(migrated_db, world, world.ns_a)

    await service.purge(world.app, world.ns_a)

    assert set(before.values()) == {1}  # one seeded row per purge table
    assert await count_all(migrated_db, world.ns_b) == before
    assert await namespace_exists(migrated_db, world.app, world.ns_b)
    assert files.objects
    assert all(key.startswith(storage_prefix(world.app, world.ns_b)) for key in files.objects)


async def test_purge_is_repeatable_after_completion(
    migrated_db: DbUrls, world: World, service: PurgeService
) -> None:
    await _mark_purging(migrated_db, world, world.ns_a)
    await service.purge(world.app, world.ns_a)

    await service.purge(world.app, world.ns_a)  # row missing: already finished

    assert not await namespace_exists(migrated_db, world.app, world.ns_a)


async def test_purge_message_for_an_active_namespace_touches_nothing(
    migrated_db: DbUrls, world: World, service: PurgeService
) -> None:
    async with owner_engine(migrated_db) as eng:
        queued = await seed_job(eng, world.app, world.ns_a)
    await _owner_sql(
        migrated_db,
        world.ns_a,
        "INSERT INTO webhook_delivery (namespace_id, job_id) VALUES (:n, :j)",
        n=world.ns_a,
        j=queued,
    )

    await service.purge(world.app, world.ns_a)  # stale or forged message: not purging

    assert await _job_state(migrated_db, world.ns_a, queued) == JobStatus.QUEUED
    assert await count_rows(migrated_db, world.ns_a, "webhook_delivery") == 1
    assert await namespace_exists(migrated_db, world.app, world.ns_a)


async def test_purge_of_another_client_apps_namespace_does_nothing(
    migrated_db: DbUrls, world: World, service: PurgeService
) -> None:
    async with owner_engine(migrated_db) as eng:
        other_app = await seed_client_app(eng, "other")
    await seed_every_table(migrated_db, world.app, world.ns_a)
    await _mark_purging(migrated_db, world, world.ns_a)

    await service.purge(other_app, world.ns_a)  # no such namespace under that client app

    assert await namespace_exists(migrated_db, world.app, world.ns_a)
    assert set((await count_all(migrated_db, world.ns_a)).values()) == {1}


async def test_queued_jobs_cancelled_without_webhook(
    migrated_db: DbUrls, world: World, service: PurgeService
) -> None:
    async with owner_engine(migrated_db) as eng:
        queued = await seed_job(eng, world.app, world.ns_a)
    await _owner_sql(
        migrated_db,
        world.ns_a,
        "INSERT INTO webhook_delivery (namespace_id, job_id) VALUES (:n, :j)",
        n=world.ns_a,
        j=queued,
    )
    await _start_running_job(migrated_db, world, world.ns_a, age_s=0)  # holds the purge at step 3
    await _mark_purging(migrated_db, world, world.ns_a)

    with pytest.raises(PurgeDeferred):
        await service.purge(world.app, world.ns_a)

    assert await _job_state(migrated_db, world.ns_a, queued) == JobStatus.CANCELLED
    assert await count_rows(migrated_db, world.ns_a, "webhook_delivery") == 0


async def test_purge_waits_for_running_jobs_bounded_by_lease(
    migrated_db: DbUrls, world: World, service: PurgeService
) -> None:
    await _start_running_job(migrated_db, world, world.ns_a, age_s=10)
    await _mark_purging(migrated_db, world, world.ns_a)

    with pytest.raises(PurgeDeferred) as waiting:
        await service.purge(world.app, world.ns_a)

    assert 0 < waiting.value.defer_s <= POLL_S
    assert await namespace_exists(migrated_db, world.app, world.ns_a)


async def test_purge_stops_waiting_once_the_running_jobs_lease_passed(
    migrated_db: DbUrls, world: World, service: PurgeService
) -> None:
    await _start_running_job(
        migrated_db, world, world.ns_a, age_s=JOB_TIMEOUT_S + GRACE_S + 5
    )  # its worker is gone
    await _mark_purging(migrated_db, world, world.ns_a)

    await service.purge(world.app, world.ns_a)

    assert not await namespace_exists(migrated_db, world.app, world.ns_a)
    assert set((await count_all(migrated_db, world.ns_a)).values()) == {0}


async def test_running_job_stops_at_step_boundary_without_webhook(
    migrated_db: DbUrls, app_db: Database, world: World
) -> None:
    async def flip_to_purging_then_checkpoint(ctx: PipelineContext, job_input: _In) -> _Out:
        await _mark_purging(migrated_db, world, world.ns_a)
        await ctx.checkpoint()
        return _Out()

    registration = PipelineRegistration(
        name="stepper", input_schema=_In, output_schema=_Out, run=flip_to_purging_then_checkpoint
    )
    recorded: list[uuid.UUID] = []
    runner = _runner(app_db, registration, recorded)
    async with owner_engine(migrated_db) as eng:
        job = await seed_job(eng, world.app, world.ns_a, pipeline="stepper")

    outcome = await runner.run(world.ns_a, job)

    assert outcome is RunOutcome.CANCELLED
    assert await _job_state(migrated_db, world.ns_a, job) == JobStatus.CANCELLED
    assert recorded == []  # the webhook scheduler was never asked
    assert await count_rows(migrated_db, world.ns_a, "webhook_delivery") == 0


async def test_purge_resumes_after_crash_between_steps(
    migrated_db: DbUrls, world: World, service: PurgeService, files: FakeFileStore
) -> None:
    await seed_every_table(migrated_db, world.app, world.ns_a, files)
    await _mark_purging(migrated_db, world, world.ns_a)
    files.fail_on_delete = True  # the delete phase commits, then the file step fails

    with pytest.raises(PurgeDeferred):
        await service.purge(world.app, world.ns_a)

    assert set((await count_all(migrated_db, world.ns_a)).values()) == {0}
    assert await namespace_exists(migrated_db, world.app, world.ns_a)  # still purging
    assert files.objects  # files not removed yet

    files.fail_on_delete = False
    await service.purge(world.app, world.ns_a)

    assert files.objects == {}
    assert not await namespace_exists(migrated_db, world.app, world.ns_a)


class _LateWriterFiles:
    """File remover that lets a row slip in after the delete phase (a fence bug)."""

    def __init__(self, urls: DbUrls, ns: uuid.UUID) -> None:
        self._urls = urls
        self._ns = ns

    async def delete_namespace_files(
        self, client_app_id: uuid.UUID, namespace_id: uuid.UUID
    ) -> None:
        await _owner_sql(
            self._urls,
            self._ns,
            "INSERT INTO collection (namespace_id, external_key) VALUES (:n, 'late')",
            n=self._ns,
        )


async def test_late_row_at_namespace_delete_logs_error_and_defers(
    migrated_db: DbUrls, admin_db: Database, world: World
) -> None:
    service = PurgeService(
        db=admin_db,
        files=_LateWriterFiles(migrated_db, world.ns_a),
        settings=SETTINGS,
        job_timeout_s=JOB_TIMEOUT_S,
        lease_grace_s=GRACE_S,
    )
    await _mark_purging(migrated_db, world, world.ns_a)

    with capture_logs() as logs, pytest.raises(PurgeDeferred):
        await service.purge(world.app, world.ns_a)

    late = [e for e in logs if e["event"] == "purge_late_row_detected"]
    assert [e["log_level"] for e in late] == ["error"]
    assert await namespace_exists(migrated_db, world.app, world.ns_a)  # next run deletes the row


async def test_no_namespaced_row_lands_after_delete_phase_starts(
    migrated_db: DbUrls, app_db: Database, world: World, service: PurgeService
) -> None:
    await _mark_purging(migrated_db, world, world.ns_a)
    release = asyncio.Event()
    holding = asyncio.Event()

    async def writer1() -> None:
        # An in-flight writer that took its FOR SHARE fence before the flip.
        async with app_db.unit_of_work(RlsContext(namespace_id=world.ns_a)) as session:
            await session.execute(
                text("SELECT status FROM namespace WHERE id = :i FOR SHARE"), {"i": world.ns_a}
            )
            await session.execute(
                text("INSERT INTO collection (namespace_id, external_key) VALUES (:n, 'w1')"),
                {"n": world.ns_a},
            )
            holding.set()
            await release.wait()

    async def writer2() -> None:
        async with app_db.unit_of_work(RlsContext(namespace_id=world.ns_a)) as session:
            await acquire_write_fence(session, world.ns_a)
            await session.execute(
                text("INSERT INTO collection (namespace_id, external_key) VALUES (:n, 'w2')"),
                {"n": world.ns_a},
            )

    first = asyncio.create_task(writer1())
    await holding.wait()
    purge = asyncio.create_task(service.purge(world.app, world.ns_a))
    await wait_for_lock_waiters(migrated_db, 1)
    second = asyncio.create_task(writer2())
    assert not purge.done()  # blocked on writer1's share lock

    release.set()
    await first
    await purge
    with pytest.raises(NamespacePurging):
        await second

    assert set((await count_all(migrated_db, world.ns_a)).values()) == {0}
    assert not await namespace_exists(migrated_db, world.app, world.ns_a)


async def test_busy_namespace_row_defers_the_purge_instead_of_failing(
    migrated_db: DbUrls, app_db: Database, admin_db: Database, world: World
) -> None:
    impatient = PurgeService(
        db=admin_db,
        files=NamespaceFileRemover(FakeFileStore()),
        settings=PurgeSettings(poll_s=POLL_S, lock_timeout_s=0.2),
        job_timeout_s=JOB_TIMEOUT_S,
        lease_grace_s=GRACE_S,
    )
    await _mark_purging(migrated_db, world, world.ns_a)

    async with app_db.unit_of_work(RlsContext(namespace_id=world.ns_a)) as holder:
        await holder.execute(
            text("SELECT status FROM namespace WHERE id = :i FOR SHARE"), {"i": world.ns_a}
        )
        with pytest.raises(PurgeDeferred) as deferred:
            await impatient.purge(world.app, world.ns_a)

    assert deferred.value.defer_s == POLL_S
    assert await namespace_exists(migrated_db, world.app, world.ns_a)


class _In(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class _Out(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class _RecordingScheduler:
    def __init__(self, recorded: list[uuid.UUID]) -> None:
        self._recorded = recorded

    async def schedule(
        self,
        session: AsyncSession,
        *,
        namespace_id: uuid.UUID,
        client_app_id: uuid.UUID,
        job_id: uuid.UUID,
    ) -> uuid.UUID | None:
        self._recorded.append(job_id)
        return None


def _runner(
    app_db: Database, registration: PipelineRegistration[_In, _Out], recorded: list[uuid.UUID]
) -> JobRunner:
    registry = PipelineRegistry()
    registry.register(registration)
    service = JobService(
        app_db,
        registry,
        context_factory=Unused(),
        webhooks=_RecordingScheduler(recorded),
    )
    status = DbNamespaceStatus(app_db)

    def context(namespace_id: uuid.UUID, job_id: uuid.UUID, attempt: int) -> PipelineContext:
        return PipelineContext(
            namespace_id=namespace_id,
            job_id=job_id,
            gateway=Unused(),
            retrieval=Unused(),
            recorder=Unused(),
            logger=structlog.get_logger(),
            namespace_status=status,
            collections=Unused(),
            chunks=Unused(),
            embedding_model="m",
        )

    return JobRunner(
        jobs=service,
        registry=registry,
        contexts=context,
        namespace_status=status,
        max_attempts=3,
        timeout_s=JOB_TIMEOUT_S,
        retry_delays=RetryDelays(base_s=0.0, max_s=0.0, jitter=lambda _: 0.0),
    )
