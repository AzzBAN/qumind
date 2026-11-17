"""Webhook scheduling and delivery against real Postgres (spec §6.7, D17, A5; plan P1-43)."""

import base64
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import cast
from unittest.mock import MagicMock

import pytest
from pydantic import SecretStr
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.auth.secrets import encrypt_secret
from qumind.core.config import WebhookSettings
from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.jobs.models import JobStatus, WebhookDeliveryStatus
from qumind.core.jobs.pipeline import PipelineContext
from qumind.core.jobs.registry import PipelineRegistry
from qumind.core.jobs.service import JobService
from qumind.core.jobs.webhook_repo import WebhookDeliveryRepo
from qumind.core.jobs.webhook_schemas import WebhookPayloadV1
from qumind.core.jobs.webhooks import DeliveryOutcome, WebhookDeliveryService, WebhookScheduler
from qumind.core.metering.service import MeteringService
from qumind.core.tenancy.models import NamespaceStatus
from qumind.core.tenancy.schemas import NamespaceRead
from qumind.core.tenancy.service import NamespaceService
from tests.fakes.echo_pipeline import ECHO_PIPELINE
from tests.fakes.webhook_sender import ScriptedSender
from tests.integration.seeding import (
    owner_engine,
    seed_client_app,
    seed_job,
    seed_namespace,
    set_namespace_status,
)
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration

ENCRYPTION_KEY = SecretStr(base64.urlsafe_b64encode(b"k" * 32).decode())
HMAC_KEY = "integration-webhook-key"
URL = "https://hooks.example.com/in"
COLLECTION = str(uuid.uuid4())
SETTINGS = WebhookSettings(max_attempts=2, retry_base_s=30.0, retry_max_s=60.0)


@dataclass(frozen=True, slots=True)
class World:
    app: uuid.UUID
    app_without_webhook: uuid.UUID
    ns_a: NamespaceRead
    ns_b: NamespaceRead
    ns_plain: NamespaceRead


async def _configure_webhook(migrated_db: DbUrls, app: uuid.UUID) -> None:
    envelope = encrypt_secret(HMAC_KEY, ENCRYPTION_KEY, app.bytes)
    async with owner_engine(migrated_db) as eng, eng.begin() as conn:
        await conn.execute(
            text("UPDATE client_app SET webhook_url = :u, webhook_secret = :s WHERE id = :i"),
            {"u": URL, "s": envelope, "i": app},
        )


@pytest.fixture
async def world(migrated_db: DbUrls, app_db: Database) -> World:
    async with owner_engine(migrated_db) as eng:
        app = await seed_client_app(eng, "with-webhook")
        plain = await seed_client_app(eng, "no-webhook")
        await seed_namespace(eng, app, "a")
        await seed_namespace(eng, app, "b")
        await seed_namespace(eng, plain, "p")
    await _configure_webhook(migrated_db, app)
    svc = NamespaceService()

    async def read(client_app: uuid.UUID, key: str) -> NamespaceRead:
        async with app_db.unit_of_work(RlsContext(client_app_id=client_app)) as s:
            return await svc.get_by_external_key(s, client_app, key)

    return World(app, plain, await read(app, "a"), await read(app, "b"), await read(plain, "p"))


@pytest.fixture
def jobs(app_db: Database) -> JobService:
    registry = PipelineRegistry()
    registry.register(ECHO_PIPELINE)
    return JobService(
        app_db,
        registry,
        context_factory=lambda _ns: cast(PipelineContext, MagicMock()),
        webhooks=WebhookScheduler(),
    )


def _delivery_service(app_db: Database, sender: ScriptedSender) -> WebhookDeliveryService:
    return WebhookDeliveryService(
        db=app_db,
        sender=sender,
        settings=SETTINGS,
        encryption_key=ENCRYPTION_KEY,
        usage=MeteringService(app_db, {}, "USD"),
        jitter=lambda _: 0.0,
    )


async def _running_job(migrated_db: DbUrls, ns: NamespaceRead) -> uuid.UUID:
    async with owner_engine(migrated_db) as eng:
        job = await seed_job(eng, ns.client_app_id, ns.id, status="running")
        async with eng.begin() as conn:
            await conn.execute(
                text("SELECT set_config('app.namespace_id', :n, true)"), {"n": str(ns.id)}
            )
            await conn.execute(text("UPDATE job SET attempts = 1 WHERE id = :i"), {"i": job})
    return job


async def _deliveries(app_db: Database, ns: NamespaceRead) -> list[tuple[uuid.UUID, str, int]]:
    async with app_db.unit_of_work(RlsContext(namespace_id=ns.id)) as session:
        rows = (
            await session.execute(text("SELECT job_id, status, attempt FROM webhook_delivery"))
        ).all()
    return [(r.job_id, r.status, r.attempt) for r in rows]


async def test_terminal_job_gets_a_delivery_in_the_same_transaction(
    jobs: JobService, world: World, app_db: Database, migrated_db: DbUrls
) -> None:
    ok = await _running_job(migrated_db, world.ns_a)
    bad = await _running_job(migrated_db, world.ns_a)

    await jobs.succeed(world.ns_a.id, ok, {"chunk_ids": []}, expected_attempts=1)
    await jobs.fail(world.ns_a.id, bad, {"code": "x", "message": "m"}, expected_attempts=1)

    assert sorted(await _deliveries(app_db, world.ns_a)) == sorted(
        [(ok, "pending", 0), (bad, "pending", 0)]
    )


async def test_cancelled_job_creates_no_delivery(
    jobs: JobService, world: World, app_db: Database, migrated_db: DbUrls
) -> None:
    job = await _running_job(migrated_db, world.ns_a)

    await jobs.cancel(world.ns_a.id, job)

    assert await _deliveries(app_db, world.ns_a) == []


async def test_purge_cancelled_job_creates_no_delivery(
    jobs: JobService, world: World, app_db: Database, migrated_db: DbUrls
) -> None:
    job = await _running_job(migrated_db, world.ns_a)
    async with owner_engine(migrated_db) as eng:
        await set_namespace_status(eng, world.app, world.ns_a.id, NamespaceStatus.PURGING.value)

    cancelled = await jobs.cancel(world.ns_a.id, job)

    assert cancelled.status is JobStatus.CANCELLED
    assert await _deliveries(app_db, world.ns_a) == []


async def test_no_webhook_url_skips_delivery(
    jobs: JobService, world: World, app_db: Database, migrated_db: DbUrls
) -> None:
    job = await _running_job(migrated_db, world.ns_plain)

    await jobs.succeed(world.ns_plain.id, job, {"chunk_ids": []}, expected_attempts=1)

    assert await _deliveries(app_db, world.ns_plain) == []


class _ExplodingScheduler(WebhookScheduler):
    """Writes the delivery row, then fails, as a crash before the commit would."""

    async def schedule(
        self,
        session: AsyncSession,
        *,
        namespace_id: uuid.UUID,
        client_app_id: uuid.UUID,
        job_id: uuid.UUID,
    ) -> uuid.UUID | None:
        await super().schedule(
            session, namespace_id=namespace_id, client_app_id=client_app_id, job_id=job_id
        )
        raise RuntimeError("crash before commit")


async def test_job_write_and_delivery_roll_back_together(
    world: World, app_db: Database, migrated_db: DbUrls
) -> None:
    job = await _running_job(migrated_db, world.ns_a)
    registry = PipelineRegistry()
    registry.register(ECHO_PIPELINE)
    service = JobService(
        app_db,
        registry,
        context_factory=lambda _ns: cast(PipelineContext, MagicMock()),
        webhooks=_ExplodingScheduler(),
    )

    with pytest.raises(RuntimeError, match="crash"):
        await service.succeed(world.ns_a.id, job, {"chunk_ids": []}, expected_attempts=1)

    assert await _deliveries(app_db, world.ns_a) == []
    assert (await service.get(world.ns_a.id, job)).status is JobStatus.RUNNING


async def test_delivery_end_to_end_marks_succeeded_and_repeat_is_a_no_op(
    jobs: JobService, world: World, app_db: Database, migrated_db: DbUrls
) -> None:
    job = await _running_job(migrated_db, world.ns_a)
    await jobs.succeed(world.ns_a.id, job, {"chunk_ids": []}, expected_attempts=1)
    ((_, _, _),) = await _deliveries(app_db, world.ns_a)
    async with app_db.unit_of_work(RlsContext(namespace_id=world.ns_a.id)) as session:
        delivery_id = (await session.execute(text("SELECT id FROM webhook_delivery"))).scalar_one()
    sender = ScriptedSender([200])
    service = _delivery_service(app_db, sender)

    first = await service.deliver(world.ns_a.id, delivery_id)
    second = await service.deliver(world.ns_a.id, delivery_id)

    assert (first, second) == (DeliveryOutcome.DELIVERED, DeliveryOutcome.SKIPPED)
    assert len(sender.posts) == 1
    payload = WebhookPayloadV1.model_validate_json(sender.posts[0].body)
    assert (payload.namespace, payload.job_id, payload.status) == ("a", job, "succeeded")
    assert await _deliveries(app_db, world.ns_a) == [(job, "succeeded", 1)]


async def test_failed_attempts_back_off_then_give_up(
    jobs: JobService, world: World, app_db: Database, migrated_db: DbUrls
) -> None:
    job = await _running_job(migrated_db, world.ns_a)
    await jobs.fail(world.ns_a.id, job, {"code": "x", "message": "m"}, expected_attempts=1)
    async with app_db.unit_of_work(RlsContext(namespace_id=world.ns_a.id)) as session:
        delivery_id = (await session.execute(text("SELECT id FROM webhook_delivery"))).scalar_one()
    service = _delivery_service(app_db, ScriptedSender([503]))

    first = await service.deliver(world.ns_a.id, delivery_id)
    async with app_db.unit_of_work(RlsContext(namespace_id=world.ns_a.id)) as session:
        due = (
            await session.execute(
                text("SELECT next_attempt_at - now() AS wait, response_code FROM webhook_delivery")
            )
        ).one()
    second = await service.deliver(world.ns_a.id, delivery_id)

    assert (first, second) == (DeliveryOutcome.RETRY_SCHEDULED, DeliveryOutcome.GAVE_UP)
    assert timedelta(seconds=20) < due.wait <= timedelta(seconds=31)
    assert due.response_code == 503
    assert await _deliveries(app_db, world.ns_a) == [(job, "failed", 2)]


async def test_purging_namespace_delivery_is_dropped(
    jobs: JobService, world: World, app_db: Database, migrated_db: DbUrls
) -> None:
    job = await _running_job(migrated_db, world.ns_a)
    await jobs.succeed(world.ns_a.id, job, {"chunk_ids": []}, expected_attempts=1)
    async with app_db.unit_of_work(RlsContext(namespace_id=world.ns_a.id)) as session:
        delivery_id = (await session.execute(text("SELECT id FROM webhook_delivery"))).scalar_one()
    async with owner_engine(migrated_db) as eng:
        await set_namespace_status(eng, world.app, world.ns_a.id, NamespaceStatus.PURGING.value)
    sender = ScriptedSender([200])

    outcome = await _delivery_service(app_db, sender).deliver(world.ns_a.id, delivery_id)

    assert outcome is DeliveryOutcome.SKIPPED
    assert sender.posts == []
    assert await _deliveries(app_db, world.ns_a) == [(job, "pending", 0)]


# Cross-namespace isolation of WebhookDeliveryRepo ---------------------------------


async def _delivery_in(
    jobs: JobService, migrated_db: DbUrls, app_db: Database, ns: NamespaceRead
) -> uuid.UUID:
    job = await _running_job(migrated_db, ns)
    await jobs.succeed(ns.id, job, {"chunk_ids": []}, expected_attempts=1)
    async with app_db.unit_of_work(RlsContext(namespace_id=ns.id)) as session:
        return cast(
            uuid.UUID, (await session.execute(text("SELECT id FROM webhook_delivery"))).scalar_one()
        )


async def test_namespace_a_cannot_read_namespace_b_delivery(
    jobs: JobService, world: World, app_db: Database, migrated_db: DbUrls
) -> None:
    delivery_b = await _delivery_in(jobs, migrated_db, app_db, world.ns_b)
    repo = WebhookDeliveryRepo()

    async with app_db.unit_of_work(RlsContext(namespace_id=world.ns_a.id)) as session:
        by_own_scope = await repo.get(session, world.ns_a.id, delivery_b)
        by_foreign_scope = await repo.get(session, world.ns_b.id, delivery_b)

    assert (by_own_scope, by_foreign_scope) == (None, None)


async def test_namespace_a_cannot_update_namespace_b_delivery(
    jobs: JobService, world: World, app_db: Database, migrated_db: DbUrls
) -> None:
    delivery_b = await _delivery_in(jobs, migrated_db, app_db, world.ns_b)
    repo = WebhookDeliveryRepo()

    async with app_db.unit_of_work(RlsContext(namespace_id=world.ns_a.id)) as session:
        own_scope = await repo.record_attempt(
            session,
            world.ns_a.id,
            delivery_b,
            expected_attempt=0,
            attempt=1,
            status=WebhookDeliveryStatus.SUCCEEDED,
            response_code=200,
            next_attempt_at=None,
        )
        foreign_scope = await repo.record_attempt(
            session,
            world.ns_b.id,
            delivery_b,
            expected_attempt=0,
            attempt=1,
            status=WebhookDeliveryStatus.SUCCEEDED,
            response_code=200,
            next_attempt_at=None,
        )

    assert (own_scope, foreign_scope) == (False, False)
    assert await _deliveries(app_db, world.ns_b) != []
    assert (await _deliveries(app_db, world.ns_b))[0][1:] == ("pending", 0)


async def test_record_attempt_is_a_compare_and_set_on_the_attempt_number(
    jobs: JobService, world: World, app_db: Database, migrated_db: DbUrls
) -> None:
    delivery = await _delivery_in(jobs, migrated_db, app_db, world.ns_a)
    repo = WebhookDeliveryRepo()
    kwargs = {
        "status": WebhookDeliveryStatus.PENDING,
        "response_code": 500,
        "next_attempt_at": datetime.now(UTC),
    }

    async with app_db.unit_of_work(RlsContext(namespace_id=world.ns_a.id)) as session:
        first = await repo.record_attempt(
            session, world.ns_a.id, delivery, expected_attempt=0, attempt=1, **kwargs
        )
        stale = await repo.record_attempt(
            session, world.ns_a.id, delivery, expected_attempt=0, attempt=1, **kwargs
        )

    assert (first, stale) == (True, False)
