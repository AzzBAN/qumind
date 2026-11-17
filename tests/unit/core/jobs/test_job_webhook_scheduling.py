"""``JobService`` schedules a webhook delivery in the terminal write, never for cancelled jobs."""

import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import cast
from unittest.mock import MagicMock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.jobs.models import Job, JobStatus
from qumind.core.jobs.pipeline import PipelineContext
from qumind.core.jobs.registry import PipelineRegistry
from qumind.core.jobs.service import JobService
from qumind.core.jobs.tasks import DELIVER_WEBHOOK_TASK, webhook_queue_id
from qumind.core.jobs.webhooks import WebhookScheduler
from tests.fakes.echo_pipeline import ECHO_PIPELINE
from tests.unit.core.jobs.test_job_service import FakeDb, FakeJobStore
from tests.unit.core.jobs.webhook_rig import FakeClients, FakeDeliveries

NS = uuid.uuid4()
APP = uuid.uuid4()


class RecordingQueue:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Mapping[str, str], str | None]] = []

    async def enqueue(
        self, name: str, args: Mapping[str, str], *, job_id: str | None = None
    ) -> bool:
        self.calls.append((name, args, job_id))
        return True


class Rig:
    def __init__(self, clients: FakeClients | None = None) -> None:
        self.events: list[str] = []
        self.store = FakeJobStore()
        self.deliveries = FakeDeliveries()
        self.queue = RecordingQueue()

        async def fence(session: AsyncSession, namespace_id: uuid.UUID) -> None:
            return None

        registry = PipelineRegistry()
        registry.register(ECHO_PIPELINE)
        self.service = JobService(
            FakeDb(self.events),
            registry,
            context_factory=lambda _ns: cast(PipelineContext, MagicMock()),
            repo=self.store,
            fence=fence,
            cancel_lock=fence,
            webhooks=WebhookScheduler(self.deliveries, clients or FakeClients(APP)),
            queue=self.queue,
        )

    def add_job(self, status: JobStatus = JobStatus.RUNNING) -> Job:
        now = datetime.now(UTC)
        job = Job(
            id=uuid.uuid4(),
            namespace_id=NS,
            client_app_id=APP,
            pipeline="echo",
            idempotency_key="k",
            request_fingerprint="fp",
            status=status.value,
            input={},
            attempts=1,
            created_at=now,
            updated_at=now,
        )
        self.store.rows[job.id] = job
        return job


async def test_succeeded_job_creates_a_pending_delivery_and_enqueues_it() -> None:
    rig = Rig()
    job = rig.add_job()

    await rig.service.succeed(NS, job.id, {"chunk_ids": []}, expected_attempts=1)

    (delivery,) = rig.deliveries.rows.values()
    assert (delivery.namespace_id, delivery.job_id, delivery.status) == (NS, job.id, "pending")
    assert rig.queue.calls == [
        (
            DELIVER_WEBHOOK_TASK,
            {"namespace_id": str(NS), "delivery_id": str(delivery.id)},
            webhook_queue_id(delivery.id),
        )
    ]


async def test_failed_job_creates_a_delivery() -> None:
    rig = Rig()
    job = rig.add_job()

    await rig.service.fail(NS, job.id, {"code": "x", "message": "m"}, expected_attempts=1)

    assert len(rig.deliveries.rows) == 1


async def test_cancelled_job_creates_no_delivery() -> None:
    rig = Rig()
    job = rig.add_job()

    await rig.service.cancel(NS, job.id)

    assert rig.deliveries.rows == {}
    assert rig.queue.calls == []


@pytest.mark.parametrize("move", ["start", "requeue"])
async def test_non_terminal_moves_create_no_delivery(move: str) -> None:
    rig = Rig()
    job = rig.add_job(JobStatus.QUEUED if move == "start" else JobStatus.RUNNING)

    if move == "start":
        await rig.service.start_attempt(NS, job.id, expected_attempts=1)
    else:
        await rig.service.requeue(NS, job.id, expected_attempts=1)

    assert rig.deliveries.rows == {}


async def test_no_webhook_url_skips_delivery_and_enqueue() -> None:
    rig = Rig(FakeClients(APP, url=None))
    job = rig.add_job()

    await rig.service.succeed(NS, job.id, {"chunk_ids": []}, expected_attempts=1)

    assert rig.deliveries.rows == {}
    assert rig.queue.calls == []


async def test_delivery_is_written_before_the_transaction_commits() -> None:
    rig = Rig()
    job = rig.add_job()
    inserted_at: list[int] = []
    original = rig.deliveries.insert

    async def spy(session: AsyncSession, namespace_id: uuid.UUID, job_id: uuid.UUID) -> object:
        inserted_at.append(len(rig.events))
        return await original(session, namespace_id, job_id)

    rig.deliveries.insert = spy  # type: ignore[method-assign,assignment]

    await rig.service.succeed(NS, job.id, {"chunk_ids": []}, expected_attempts=1)

    assert inserted_at[0] <= rig.events.index("commit")  # inserted before the commit event
    assert "commit" not in rig.events[: inserted_at[0]]
