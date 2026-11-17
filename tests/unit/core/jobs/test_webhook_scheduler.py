"""``WebhookScheduler``: a delivery row only when the client app can receive one."""

import uuid

import pytest

from qumind.core.jobs.webhooks import WebhookScheduler
from tests.unit.core.jobs.webhook_rig import FakeClients, FakeDb, FakeDeliveries

NS = uuid.uuid4()
APP = uuid.uuid4()
JOB = uuid.uuid4()


async def _schedule(clients: FakeClients, deliveries: FakeDeliveries) -> uuid.UUID | None:
    scheduler = WebhookScheduler(deliveries=deliveries, clients=clients)
    async with FakeDb().unit_of_work(None) as session:  # type: ignore[arg-type]
        return await scheduler.schedule(session, namespace_id=NS, client_app_id=APP, job_id=JOB)


async def test_configured_client_app_gets_a_pending_delivery() -> None:
    deliveries = FakeDeliveries()

    delivery_id = await _schedule(FakeClients(APP), deliveries)

    assert delivery_id is not None
    row = deliveries.rows[delivery_id]
    assert (row.namespace_id, row.job_id, row.status) == (NS, JOB, "pending")


@pytest.mark.parametrize(
    "clients",
    [
        FakeClients(APP, url=None),
        FakeClients(APP, secret=None),
        FakeClients(APP, url=None, secret=None),
        FakeClients(uuid.uuid4()),
    ],
    ids=["no_url", "no_secret", "nothing_configured", "unknown_client_app"],
)
async def test_no_webhook_url_skips_delivery(clients: FakeClients) -> None:
    deliveries = FakeDeliveries()

    delivery_id = await _schedule(clients, deliveries)

    assert delivery_id is None
    assert deliveries.rows == {}
