# test SQL interpolates module constants only, never input
"""Jobs and sweeper through the real arq worker, Redis, and Postgres (plan P1-41)."""

import uuid
from collections.abc import AsyncIterator, Mapping
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, ConfigDict
from sqlalchemy import text

from qumind.core.config import (
    FetchSettings,
    ModelRetrySettings,
    ModelRole,
    SweepSettings,
    TopicSettings,
)
from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.documents.deletion import DocumentDeletion
from qumind.core.documents.service import DocumentService
from qumind.core.ingestion.commands import DocumentCommands
from qumind.core.jobs.arq_queue import ArqTaskQueue
from qumind.core.jobs.context import DbNamespaceStatus, PipelineContextFactory
from qumind.core.jobs.handlers import TaskHandlers
from qumind.core.jobs.models import JobStatus
from qumind.core.jobs.pipeline import PipelineContext, PipelineRegistration
from qumind.core.jobs.registry import PipelineRegistry
from qumind.core.jobs.runner import JobRunner
from qumind.core.jobs.service import JobService
from qumind.core.jobs.sweeper import Sweeper, SweepRepo
from qumind.core.jobs.tasks import RUN_JOB_TASK, RetryDelays, run_job_queue_id
from qumind.core.llm.errors import ModelUnavailable
from qumind.core.llm.gateway import ModelGateway
from qumind.core.metering.service import MeteringService
from qumind.core.net import AddressPolicy
from qumind.core.retrieval.targeted import TargetedRetriever
from qumind.core.topics.service import TopicService
from tests.fakes.echo_pipeline import ECHO_PIPELINE
from tests.fakes.file_store import FakeFileStore
from tests.integration.jobs.harness import MAX_ATTEMPTS, Unused, job_args, run_burst
from tests.integration.seeding import (
    owner_engine,
    seed_client_app,
    seed_job,
    seed_namespace,
    set_namespace_status,
)
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration

LEASE_S = 60.0
NO_DELAY = RetryDelays(base_s=0.0, max_s=0.0, jitter=lambda _: 0.0)
PREFIX = "app/ns/coll/doc"


class In(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    n: int = 1


class Out(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    doubled: int


class Calls:
    count = 0


async def _double(ctx: PipelineContext, job_input: In) -> Out:
    await ctx.checkpoint()
    return Out(doubled=job_input.n * 2)


async def _flaky(ctx: PipelineContext, job_input: In) -> Out:
    Calls.count += 1
    raise ModelUnavailable(ModelRole.GENERATOR, attempts=3)


DOUBLE = PipelineRegistration(name="double", input_schema=In, output_schema=Out, run=_double)
FLAKY = PipelineRegistration(name="flaky", input_schema=In, output_schema=Out, run=_flaky)


class Stack:
    def __init__(
        self,
        db: Database,
        queue: ArqTaskQueue,
        redis_url: str,
        urls: DbUrls,
        client: httpx.AsyncClient,
    ) -> None:
        self.db = db
        self.queue = queue
        self.redis_url = redis_url
        self.urls = urls
        self.files = FakeFileStore()
        registry = PipelineRegistry()
        for registration in (DOUBLE, FLAKY, ECHO_PIPELINE):
            registry.register(registration)
        gateway = ModelGateway(models={}, retry=ModelRetrySettings(), client=client)
        topics = TopicService(TopicSettings())
        contexts = PipelineContextFactory(
            db=db,
            gateway=gateway,
            recorders=MeteringService(db, {}, "USD"),
            targeted=TargetedRetriever(topics),
            embedding_model="m",
        )
        self.jobs = JobService(db, registry, context_factory=contexts.for_prevalidate)
        runner = JobRunner(
            jobs=self.jobs,
            registry=registry,
            contexts=contexts.for_attempt,
            namespace_status=DbNamespaceStatus(db),
            max_attempts=MAX_ATTEMPTS,
            timeout_s=LEASE_S,
            retry_delays=NO_DELAY,
        )
        policy = AddressPolicy.from_settings(FetchSettings())
        cleanup = DocumentCommands(
            db,
            DocumentService(
                max_document_bytes=1000,
                max_file_bytes=1000,
                file_store=self.files,
                fetch_policy=policy,
            ),
            queue,
            deletion=DocumentDeletion(file_store=self.files, topics=topics),
        )
        self.sweeper = Sweeper(
            scan=SweepRepo(db),
            db=db,
            queue=queue,
            fetches=Unused(),
            settings=SweepSettings(),
            job_timeout_s=LEASE_S,
        )
        self.handlers = TaskHandlers(
            indexing=Unused(),
            fetches=Unused(),
            cleanup=cleanup,
            jobs=runner,
            sweeper=self.sweeper,
            max_attempts=MAX_ATTEMPTS,
            retry_delays=NO_DELAY,
        )

    async def enqueue_run(self, ns: uuid.UUID, job_id: uuid.UUID) -> bool:
        return await self.queue.enqueue(
            RUN_JOB_TASK, job_args(ns, job_id), job_id=run_job_queue_id(job_id)
        )

    async def run(self) -> None:
        await run_burst(self.redis_url, self.handlers)

    async def owner_exec(self, ns: uuid.UUID, sql: str, params: Mapping[str, Any]) -> None:
        async with owner_engine(self.urls) as eng, eng.begin() as conn:
            await conn.execute(
                text("SELECT set_config('app.namespace_id', :n, true)"), {"n": str(ns)}
            )
            await conn.execute(text(sql), dict(params))


@pytest.fixture
async def http_client() -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient() as client:
        yield client


@pytest.fixture
async def stack(
    app_db: Database,
    queue: ArqTaskQueue,
    redis_url: str,
    migrated_db: DbUrls,
    http_client: httpx.AsyncClient,
) -> Stack:
    return Stack(app_db, queue, redis_url, migrated_db, http_client)


@pytest.fixture
async def world(migrated_db: DbUrls) -> tuple[uuid.UUID, uuid.UUID]:
    async with owner_engine(migrated_db) as eng:
        app = await seed_client_app(eng, "worker-app")
        return app, await seed_namespace(eng, app, "ns")


async def _seed(
    urls: DbUrls,
    world: tuple[uuid.UUID, uuid.UUID],
    pipeline: str,
    job_input: Mapping[str, Any] | None = None,
    status: str = "queued",
) -> uuid.UUID:
    app, ns = world
    async with owner_engine(urls) as eng:
        return await seed_job(
            eng, app, ns, pipeline=pipeline, job_input=job_input or {}, status=status
        )


async def test_run_job_succeeds_and_records_output(
    stack: Stack, migrated_db: DbUrls, world: tuple[uuid.UUID, uuid.UUID]
) -> None:
    job_id = await _seed(migrated_db, world, "double", {"n": 2})
    assert await stack.enqueue_run(world[1], job_id)

    await stack.run()

    job = await stack.jobs.get(world[1], job_id)
    assert (job.status, job.output, job.attempts) == (JobStatus.SUCCEEDED, {"doubled": 4}, 1)


async def test_transient_failures_retry_then_model_unavailable(
    stack: Stack, migrated_db: DbUrls, world: tuple[uuid.UUID, uuid.UUID]
) -> None:
    Calls.count = 0
    job_id = await _seed(migrated_db, world, "flaky")
    await stack.enqueue_run(world[1], job_id)

    await stack.run()

    job = await stack.jobs.get(world[1], job_id)
    assert (job.status, job.attempts, Calls.count) == (JobStatus.FAILED, MAX_ATTEMPTS, 3)
    assert job.error is not None
    assert job.error["code"] == "model_unavailable"


async def test_job_on_unindexed_collection_fails_content_not_ready(
    stack: Stack, migrated_db: DbUrls, world: tuple[uuid.UUID, uuid.UUID]
) -> None:
    collection = uuid.uuid4()
    await stack.owner_exec(
        world[1],
        "INSERT INTO collection (id, namespace_id, external_key) VALUES (:c, :n, 'empty')",
        {"c": collection, "n": world[1]},
    )
    job_id = await _seed(
        migrated_db,
        world,
        "echo",
        {"collection_ids": [str(collection)], "embedding_model": "m"},
    )
    await stack.enqueue_run(world[1], job_id)

    await stack.run()

    job = await stack.jobs.get(world[1], job_id)
    assert (job.status, job.attempts) == (JobStatus.FAILED, 1)
    assert job.error is not None
    assert job.error["code"] == "content_not_ready"


async def test_sweeper_requeues_stale_queued_jobs(
    stack: Stack, migrated_db: DbUrls, world: tuple[uuid.UUID, uuid.UUID]
) -> None:
    job_id = await _seed(migrated_db, world, "double", {"n": 5})  # never enqueued: lost
    await stack.owner_exec(
        world[1],
        "UPDATE job SET updated_at = now() - interval '2 hours' WHERE id = :i",
        {"i": job_id},
    )

    report = await stack.sweeper.sweep()
    await stack.run()

    job = await stack.jobs.get(world[1], job_id)
    assert report.queued_jobs == 1
    assert (job.status, job.output) == (JobStatus.SUCCEEDED, {"doubled": 10})


async def test_sweeper_does_not_requeue_recent_queued_jobs(
    stack: Stack, migrated_db: DbUrls, world: tuple[uuid.UUID, uuid.UUID]
) -> None:
    await _seed(migrated_db, world, "double")

    report = await stack.sweeper.sweep()

    assert report.queued_jobs == 0


async def test_sweeper_requeues_due_storage_deletions(
    stack: Stack, world: tuple[uuid.UUID, uuid.UUID]
) -> None:
    deletion = uuid.uuid4()
    await stack.owner_exec(
        world[1],
        "INSERT INTO storage_deletion (id, namespace_id, storage_prefix, next_attempt_at) "
        "VALUES (:i, :n, :p, now() - interval '1 minute')",
        {"i": deletion, "n": world[1], "p": PREFIX},
    )
    stack.files.objects = {f"{PREFIX}/a": b"1", "other/b": b"2"}

    report = await stack.sweeper.sweep()
    await stack.run()

    assert report.storage_deletions == 1
    assert stack.files.objects == {"other/b": b"2"}
    await _assert_deletion_row_gone(stack, world[1], deletion)


async def _assert_deletion_row_gone(stack: Stack, ns: uuid.UUID, deletion: uuid.UUID) -> None:
    async with stack.db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        count = (
            await session.execute(
                text("SELECT count(*) FROM storage_deletion WHERE id = :i"), {"i": deletion}
            )
        ).scalar()
    assert count == 0


async def test_attempt_past_lease_is_treated_as_stopped(
    stack: Stack, migrated_db: DbUrls, world: tuple[uuid.UUID, uuid.UUID]
) -> None:
    job_id = await _seed(migrated_db, world, "double", {"n": 3}, status="running")
    await stack.owner_exec(
        world[1],
        "UPDATE job SET attempts = 1, started_at = now() - interval '2 hours' WHERE id = :i",
        {"i": job_id},
    )
    await stack.enqueue_run(world[1], job_id)

    await stack.run()

    job = await stack.jobs.get(world[1], job_id)
    assert (job.status, job.output, job.attempts) == (JobStatus.SUCCEEDED, {"doubled": 6}, 2)


async def test_running_job_past_lease_is_recovered_by_sweeper(
    stack: Stack, migrated_db: DbUrls, world: tuple[uuid.UUID, uuid.UUID]
) -> None:
    # A crashed worker left the job `running`; its run_job task was lost with it (no enqueue).
    job_id = await _seed(migrated_db, world, "double", {"n": 4}, status="running")
    await stack.owner_exec(
        world[1],
        "UPDATE job SET attempts = 1, started_at = now() - interval '2 hours' WHERE id = :i",
        {"i": job_id},
    )

    report = await stack.sweeper.sweep()
    await stack.run()

    job = await stack.jobs.get(world[1], job_id)
    assert report.queued_jobs == 1
    assert (job.status, job.output, job.attempts) == (JobStatus.SUCCEEDED, {"doubled": 8}, 2)


async def test_sweeper_leaves_a_running_job_inside_its_lease_alone(
    stack: Stack, migrated_db: DbUrls, world: tuple[uuid.UUID, uuid.UUID]
) -> None:
    job_id = await _seed(migrated_db, world, "double", status="running")
    await stack.owner_exec(
        world[1],
        "UPDATE job SET attempts = 1, started_at = now() - interval '90 seconds' WHERE id = :i",
        {"i": job_id},  # past the runner timeout (60s) but inside timeout + grace (120s)
    )

    report = await stack.sweeper.sweep()

    assert report.queued_jobs == 0
    assert (await stack.jobs.get(world[1], job_id)).status is JobStatus.RUNNING


async def test_attempt_within_lease_is_left_alone(
    stack: Stack, migrated_db: DbUrls, world: tuple[uuid.UUID, uuid.UUID]
) -> None:
    job_id = await _seed(migrated_db, world, "double", status="running")
    await stack.owner_exec(
        world[1],
        "UPDATE job SET attempts = 1, started_at = now() WHERE id = :i",
        {"i": job_id},
    )
    await stack.enqueue_run(world[1], job_id)

    await stack.run()

    job = await stack.jobs.get(world[1], job_id)
    assert (job.status, job.attempts) == (JobStatus.RUNNING, 1)


async def test_attempt_within_lease_grace_is_left_alone(
    stack: Stack, migrated_db: DbUrls, world: tuple[uuid.UUID, uuid.UUID]
) -> None:
    job_id = await _seed(migrated_db, world, "double", status="running")
    await stack.owner_exec(
        world[1],
        "UPDATE job SET attempts = 1, started_at = now() - interval '90 seconds' WHERE id = :i",
        {"i": job_id},  # past timeout_s (60s) but inside timeout_s + lease_grace_s (120s)
    )
    await stack.enqueue_run(world[1], job_id)

    await stack.run()

    job = await stack.jobs.get(world[1], job_id)
    assert (job.status, job.attempts) == (JobStatus.RUNNING, 1)


async def test_purging_namespace_cancels_job_without_running_it(
    stack: Stack, migrated_db: DbUrls, world: tuple[uuid.UUID, uuid.UUID]
) -> None:
    Calls.count = 0
    job_id = await _seed(migrated_db, world, "flaky")
    async with owner_engine(migrated_db) as eng:
        await set_namespace_status(eng, world[0], world[1], "purging")
    await stack.enqueue_run(world[1], job_id)

    await stack.run()

    job = await stack.jobs.get(world[1], job_id)
    assert (job.status, Calls.count) == (JobStatus.CANCELLED, 0)
