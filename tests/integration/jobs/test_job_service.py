"""``JobService`` and ``JobRepo`` against real Postgres: idempotency, fence, isolation (A6, D17)."""

import asyncio
import uuid
from dataclasses import dataclass
from typing import cast
from unittest.mock import MagicMock

import pytest
from sqlalchemy import text

from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.jobs.errors import (
    IdempotencyKeyConflict,
    InvalidJobTransition,
    JobLeaseLost,
    JobNotFound,
)
from qumind.core.jobs.models import JobStatus
from qumind.core.jobs.pipeline import PipelineContext
from qumind.core.jobs.registry import PipelineRegistry
from qumind.core.jobs.repo import JobRepo
from qumind.core.jobs.schemas import SubmitResult
from qumind.core.jobs.service import JobService
from qumind.core.tenancy.errors import NamespaceFrozen, NamespacePurging
from qumind.core.tenancy.models import NamespaceStatus
from qumind.core.tenancy.schemas import NamespaceRead
from qumind.core.tenancy.service import NamespaceService
from tests.fakes.echo_pipeline import ECHO_PIPELINE
from tests.integration.seeding import (
    owner_engine,
    seed_client_app,
    seed_job,
    seed_namespace,
    set_namespace_status,
)
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration

COLLECTION = str(uuid.uuid4())


@dataclass(frozen=True, slots=True)
class World:
    app: uuid.UUID
    ns_a: NamespaceRead
    ns_b: NamespaceRead
    other_app_ns: NamespaceRead


@pytest.fixture
async def world(migrated_db: DbUrls, app_db: Database) -> World:
    async with owner_engine(migrated_db) as eng:
        app = await seed_client_app(eng, "a")
        other = await seed_client_app(eng, "b")
        await seed_namespace(eng, app, "a")
        await seed_namespace(eng, app, "b")
        await seed_namespace(eng, other, "c")
    svc = NamespaceService()

    async def read(client_app: uuid.UUID, key: str) -> NamespaceRead:
        async with app_db.unit_of_work(RlsContext(client_app_id=client_app)) as s:
            return await svc.get_by_external_key(s, client_app, key)

    return World(app, await read(app, "a"), await read(app, "b"), await read(other, "c"))


@pytest.fixture
def service(app_db: Database) -> JobService:
    registry = PipelineRegistry()
    registry.register(ECHO_PIPELINE)
    return JobService(
        app_db, registry, context_factory=lambda _ns: cast(PipelineContext, MagicMock())
    )


async def _submit(
    service: JobService, ns: NamespaceRead, key: str = "k1", model: str = "m"
) -> SubmitResult:
    return await service.submit(
        ns,
        pipeline="echo",
        idempotency_key=key,
        job_input={"collection_ids": [COLLECTION], "embedding_model": model},
    )


async def _set_status(migrated_db: DbUrls, ns: NamespaceRead, status: NamespaceStatus) -> None:
    async with owner_engine(migrated_db) as eng:
        await set_namespace_status(eng, ns.client_app_id, ns.id, status.value)


async def test_same_idempotency_key_returns_same_job(service: JobService, world: World) -> None:
    first = await _submit(service, world.ns_a)
    second = await _submit(service, world.ns_a)

    assert (first.is_duplicate, second.is_duplicate) == (False, True)
    assert second.job.id == first.job.id
    assert first.job.status is JobStatus.QUEUED


async def test_concurrent_same_key_submissions_create_one_job(
    service: JobService, world: World
) -> None:
    results = await asyncio.gather(*(_submit(service, world.ns_a) for _ in range(4)))

    assert len({r.job.id for r in results}) == 1
    assert sum(not r.is_duplicate for r in results) == 1


async def test_same_key_other_namespace_conflicts(service: JobService, world: World) -> None:
    await _submit(service, world.ns_a)

    with pytest.raises(IdempotencyKeyConflict):
        await _submit(service, world.ns_b)


async def test_same_key_other_client_app_is_independent(service: JobService, world: World) -> None:
    await _submit(service, world.ns_a)

    result = await _submit(service, world.other_app_ns)

    assert result.is_duplicate is False


async def test_same_key_different_body_conflicts(service: JobService, world: World) -> None:
    await _submit(service, world.ns_a, model="m1")

    with pytest.raises(IdempotencyKeyConflict):
        await _submit(service, world.ns_a, model="m2")


async def test_frozen_namespace_rejects_new_jobs(
    service: JobService, world: World, migrated_db: DbUrls
) -> None:
    await _set_status(migrated_db, world.ns_a, NamespaceStatus.FROZEN)
    frozen = world.ns_a.model_copy(update={"status": NamespaceStatus.FROZEN})

    with pytest.raises(NamespaceFrozen):
        await _submit(service, frozen)


async def test_frozen_namespace_still_runs_accepted_jobs(
    service: JobService, world: World, migrated_db: DbUrls
) -> None:
    job = (await _submit(service, world.ns_a)).job
    await _set_status(migrated_db, world.ns_a, NamespaceStatus.FROZEN)

    running = await service.start_attempt(world.ns_a.id, job.id, expected_attempts=0)

    assert running.status is JobStatus.RUNNING


async def test_lifecycle_persists_attempts_and_results(service: JobService, world: World) -> None:
    ns = world.ns_a.id
    job = (await _submit(service, world.ns_a)).job

    await service.start_attempt(ns, job.id, expected_attempts=0)
    await service.requeue(ns, job.id, expected_attempts=1)
    await service.start_attempt(ns, job.id, expected_attempts=1)
    done = await service.succeed(ns, job.id, {"chunk_ids": []}, expected_attempts=2)
    stored = await service.get(ns, job.id)

    assert stored == done
    assert (done.status, done.attempts, done.output) == (JobStatus.SUCCEEDED, 2, {"chunk_ids": []})
    assert done.started_at is not None
    assert done.finished_at is not None


async def test_invalid_transition_rejected(service: JobService, world: World) -> None:
    ns = world.ns_a.id
    job = (await _submit(service, world.ns_a)).job

    with pytest.raises(InvalidJobTransition):
        await service.succeed(ns, job.id, {}, expected_attempts=0)
    await service.start_attempt(ns, job.id, expected_attempts=0)
    await service.fail(ns, job.id, {"code": "boom"}, expected_attempts=1)
    with pytest.raises(InvalidJobTransition):
        await service.start_attempt(ns, job.id, expected_attempts=1)

    assert (await service.get(ns, job.id)).status is JobStatus.FAILED


@pytest.mark.parametrize("operation", ["start_attempt", "requeue", "succeed", "fail"])
async def test_old_attempt_cannot_write_over_a_newer_attempt(
    service: JobService, world: World, app_db: Database, operation: str
) -> None:
    ns = world.ns_a.id
    job = (await _submit(service, world.ns_a)).job
    await service.start_attempt(ns, job.id, expected_attempts=0)  # attempt 1 (lease expires)
    await service.requeue(ns, job.id, expected_attempts=1)  # takeover ...
    await service.start_attempt(ns, job.id, expected_attempts=1)  # ... attempt 2 holds the lease
    calls = {
        "start_attempt": lambda: service.start_attempt(ns, job.id, expected_attempts=0),
        "requeue": lambda: service.requeue(ns, job.id, expected_attempts=1),
        "succeed": lambda: service.succeed(ns, job.id, {"late": True}, expected_attempts=1),
        "fail": lambda: service.fail(ns, job.id, {"code": "late"}, expected_attempts=1),
    }

    with pytest.raises(JobLeaseLost):
        await calls[operation]()

    row = await service.get(ns, job.id)
    assert (row.status, row.attempts, row.output, row.error) == (JobStatus.RUNNING, 2, None, None)
    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        repo_miss = await JobRepo().transition(
            session,
            ns,
            job.id,
            from_statuses=[JobStatus.RUNNING],
            to_status=JobStatus.SUCCEEDED,
            expected_attempts=1,
        )
    assert repo_miss is None


async def test_job_write_rejected_when_namespace_purging(
    service: JobService, world: World, migrated_db: DbUrls
) -> None:
    job = (await _submit(service, world.ns_a)).job
    await _set_status(migrated_db, world.ns_a, NamespaceStatus.PURGING)

    with pytest.raises(NamespacePurging):
        await service.start_attempt(world.ns_a.id, job.id, expected_attempts=0)
    with pytest.raises(NamespacePurging):
        await _submit(service, world.ns_a, key="new")

    assert (await service.get(world.ns_a.id, job.id)).status is JobStatus.QUEUED


async def test_cancel_allowed_when_namespace_purging(
    service: JobService, world: World, migrated_db: DbUrls
) -> None:
    queued = (await _submit(service, world.ns_a, key="q")).job
    running = (await _submit(service, world.ns_a, key="r")).job
    await service.start_attempt(world.ns_a.id, running.id, expected_attempts=0)
    await _set_status(migrated_db, world.ns_a, NamespaceStatus.PURGING)

    first = await service.cancel(world.ns_a.id, queued.id)
    second = await service.cancel(world.ns_a.id, running.id)

    assert (first.status, second.status) == (JobStatus.CANCELLED, JobStatus.CANCELLED)
    assert second.finished_at is not None


# Cross-namespace isolation (repo level) -------------------------------------------


async def test_namespace_a_cannot_read_namespace_b_job(
    service: JobService, world: World, app_db: Database
) -> None:
    job_b = (await _submit(service, world.ns_b, key="b")).job

    with pytest.raises(JobNotFound):
        await service.get(world.ns_a.id, job_b.id)
    async with app_db.unit_of_work(RlsContext(namespace_id=world.ns_a.id)) as session:
        # explicit namespace filter holds even when RLS context is the caller's own
        leaked = await JobRepo().get_by_id(session, world.ns_b.id, job_b.id)
    assert leaked is None


async def test_namespace_a_cannot_update_namespace_b_job(
    service: JobService, world: World, app_db: Database
) -> None:
    job_b = (await _submit(service, world.ns_b, key="b")).job

    with pytest.raises(JobNotFound):
        await service.start_attempt(world.ns_a.id, job_b.id, expected_attempts=0)
    with pytest.raises(JobNotFound):
        await service.cancel(world.ns_a.id, job_b.id)
    async with app_db.unit_of_work(RlsContext(namespace_id=world.ns_a.id)) as session:
        moved = await JobRepo().transition(
            session,
            world.ns_b.id,
            job_b.id,
            from_statuses=[JobStatus.QUEUED],
            to_status=JobStatus.CANCELLED,
        )

    assert moved is None
    assert (await service.get(world.ns_b.id, job_b.id)).status is JobStatus.QUEUED


async def test_namespace_a_cannot_delete_namespace_b_job_as_owner(
    migrated_db: DbUrls, world: World
) -> None:
    async with owner_engine(migrated_db) as eng:
        job_b = await seed_job(eng, world.app, world.ns_b.id)
    async with owner_engine(migrated_db) as eng, eng.begin() as conn:
        await conn.execute(
            text("SELECT set_config('app.namespace_id', :n, true)"), {"n": str(world.ns_a.id)}
        )
        deleted = (await conn.execute(text("DELETE FROM job WHERE id = :i"), {"i": job_b})).rowcount
    async with owner_engine(migrated_db) as eng, eng.begin() as conn:
        await conn.execute(
            text("SELECT set_config('app.namespace_id', :n, true)"), {"n": str(world.ns_b.id)}
        )
        left = (await conn.execute(text("SELECT count(*) FROM job"))).scalar_one()

    assert (deleted, left) == (0, 1)
