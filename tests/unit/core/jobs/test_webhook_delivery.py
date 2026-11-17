"""``WebhookDeliveryService``: signed delivery, retry with backoff, give-up, no-op repeats."""

import json
import uuid
from collections.abc import Callable
from datetime import timedelta

import pytest
import structlog.testing
import time_machine

from qumind.core.config import WebhookSettings
from qumind.core.jobs.models import WebhookDeliveryStatus
from qumind.core.jobs.webhook_schemas import WebhookPayloadV1
from qumind.core.jobs.webhook_sender import SendFailure, WebhookSendFailed
from qumind.core.jobs.webhook_signing import (
    SIGNATURE_HEADER,
    TIMESTAMP_HEADER,
    verify_signature,
)
from qumind.core.jobs.webhooks import DeliveryOutcome, WebhookDeliveryService
from qumind.core.tenancy.models import NamespaceStatus
from tests.fakes.webhook_sender import ScriptedSender
from tests.unit.core.jobs.webhook_rig import (
    ENCRYPTION_KEY,
    NOW,
    SIGNING_KEY,
    URL,
    FakeClients,
    FakeDb,
    FakeDeliveries,
    FakeJobs,
    FakeNamespaces,
    FakeUsage,
    allow_fence,
    purging_fence,
)

MAX_ATTEMPTS = 3
BASE_S = 30.0
SETTINGS = WebhookSettings(max_attempts=MAX_ATTEMPTS, retry_base_s=BASE_S, retry_max_s=3600.0)


class Rig:
    def __init__(self, *, job_status: str = "succeeded", script: list[int | Exception]) -> None:
        self.ns = uuid.uuid4()
        self.app = uuid.uuid4()
        self.db = FakeDb()
        self.sender = ScriptedSender(script)
        self.deliveries = FakeDeliveries()
        self.clients = FakeClients(self.app)
        self.jobs = FakeJobs()
        self.namespaces = FakeNamespaces(self.ns, self.app)
        self.job = self.jobs.add(self.ns, self.app, status=job_status)
        self.fence: Callable[..., object] = allow_fence

    async def delivery_id(self) -> uuid.UUID:
        row = await self.deliveries.insert(None, self.ns, self.job.id)  # type: ignore[arg-type]
        return row.id

    def service(self) -> WebhookDeliveryService:
        return WebhookDeliveryService(
            db=self.db,
            sender=self.sender,
            settings=SETTINGS,
            encryption_key=ENCRYPTION_KEY,
            usage=FakeUsage(),
            deliveries=self.deliveries,
            jobs=self.jobs,
            namespaces=self.namespaces,
            clients=self.clients,
            fence=self.fence,  # type: ignore[arg-type]
            clock=lambda: NOW,
            jitter=lambda _: 0.0,
        )


@pytest.fixture
def ok() -> Rig:
    return Rig(script=[200])


async def test_delivery_posts_a_signed_v1_payload_and_marks_succeeded(ok: Rig) -> None:
    delivery_id = await ok.delivery_id()

    outcome = await ok.service().deliver(ok.ns, delivery_id)

    assert outcome is DeliveryOutcome.DELIVERED
    post = ok.sender.posts[0]
    assert post.url == URL
    payload = WebhookPayloadV1.model_validate_json(post.body)
    assert (payload.delivery_id, payload.job_id) == (delivery_id, ok.job.id)
    assert payload.status == "succeeded"
    assert (payload.namespace, payload.pipeline) == ("org-1", "echo")
    assert payload.output == {"chunk_ids": []}
    assert payload.error is None
    assert post.headers[TIMESTAMP_HEADER] == str(int(NOW.timestamp()))
    with time_machine.travel(NOW, tick=False):
        verify_signature(
            SIGNING_KEY,
            post.headers[TIMESTAMP_HEADER],
            post.headers[SIGNATURE_HEADER],
            post.body,
        )
    row = ok.deliveries.rows[delivery_id]
    assert (row.status, row.attempt, row.response_code) == ("succeeded", 1, 200)


async def test_failed_job_payload_carries_the_error() -> None:
    rig = Rig(job_status="failed", script=[200])

    await rig.service().deliver(rig.ns, await rig.delivery_id())

    payload = json.loads(rig.sender.posts[0].body)
    assert (payload["status"], payload["output"]) == ("failed", None)
    assert payload["error"]["code"] == "model_unavailable"


async def test_delivery_retries_with_backoff_then_gives_up() -> None:
    rig = Rig(script=[500, 503, 500])
    delivery_id = await rig.delivery_id()
    row = rig.deliveries.rows[delivery_id]
    service = rig.service()

    first = await service.deliver(rig.ns, delivery_id)
    after_first = (row.status, row.attempt, row.response_code, row.next_attempt_at)
    second = await service.deliver(rig.ns, delivery_id)
    after_second = (row.status, row.attempt, row.response_code, row.next_attempt_at)
    third = await service.deliver(rig.ns, delivery_id)

    assert (first, second, third) == (
        DeliveryOutcome.RETRY_SCHEDULED,
        DeliveryOutcome.RETRY_SCHEDULED,
        DeliveryOutcome.GAVE_UP,
    )
    assert after_first == ("pending", 1, 500, NOW + timedelta(seconds=BASE_S))
    assert after_second == ("pending", 2, 503, NOW + timedelta(seconds=2 * BASE_S))
    assert (row.status, row.attempt, row.response_code) == ("failed", 3, 500)
    assert len(rig.sender.posts) == MAX_ATTEMPTS


async def test_retries_reuse_the_same_delivery_id() -> None:
    rig = Rig(script=[500, 200])
    delivery_id = await rig.delivery_id()
    service = rig.service()

    await service.deliver(rig.ns, delivery_id)
    await service.deliver(rig.ns, delivery_id)

    ids = {json.loads(p.body)["delivery_id"] for p in rig.sender.posts}
    assert ids == {str(delivery_id)}


@pytest.mark.parametrize("status", [200, 201, 204, 299])
async def test_any_2xx_counts_as_delivered(status: int) -> None:
    rig = Rig(script=[status])

    outcome = await rig.service().deliver(rig.ns, await rig.delivery_id())

    assert outcome is DeliveryOutcome.DELIVERED


@pytest.mark.parametrize("status", [199, 301, 302, 400, 404, 410, 429, 500])
async def test_non_2xx_is_not_delivered_and_redirects_are_not_followed(status: int) -> None:
    rig = Rig(script=[status])
    delivery_id = await rig.delivery_id()

    outcome = await rig.service().deliver(rig.ns, delivery_id)

    assert outcome is DeliveryOutcome.RETRY_SCHEDULED
    assert len(rig.sender.posts) == 1
    assert rig.deliveries.rows[delivery_id].response_code == status


async def test_network_failure_is_retried_without_a_response_code() -> None:
    rig = Rig(script=[WebhookSendFailed(SendFailure.TIMEOUT)])
    delivery_id = await rig.delivery_id()

    outcome = await rig.service().deliver(rig.ns, delivery_id)

    row = rig.deliveries.rows[delivery_id]
    assert outcome is DeliveryOutcome.RETRY_SCHEDULED
    assert (row.status, row.attempt, row.response_code) == ("pending", 1, None)


@pytest.mark.parametrize("final", ["succeeded", "failed"])
async def test_repeat_run_after_completion_is_a_no_op(final: str) -> None:
    rig = Rig(script=[200])
    delivery_id = await rig.delivery_id()
    row = rig.deliveries.rows[delivery_id]
    row.status, row.attempt = final, 2

    outcome = await rig.service().deliver(rig.ns, delivery_id)

    assert outcome is DeliveryOutcome.SKIPPED
    assert rig.sender.posts == []
    assert (row.status, row.attempt) == (final, 2)


async def test_unknown_delivery_is_skipped(ok: Rig) -> None:
    assert await ok.service().deliver(ok.ns, uuid.uuid4()) is DeliveryOutcome.SKIPPED
    assert ok.sender.posts == []


async def test_delivery_of_another_namespace_is_skipped(ok: Rig) -> None:
    delivery_id = await ok.delivery_id()

    outcome = await ok.service().deliver(uuid.uuid4(), delivery_id)

    assert outcome is DeliveryOutcome.SKIPPED
    assert ok.sender.posts == []


async def test_purging_namespace_gets_no_delivery(ok: Rig) -> None:
    ok.namespaces.row.status = NamespaceStatus.PURGING

    outcome = await ok.service().deliver(ok.ns, await ok.delivery_id())

    assert outcome is DeliveryOutcome.SKIPPED
    assert ok.sender.posts == []


async def test_purge_starting_during_the_send_drops_the_result(ok: Rig) -> None:
    delivery_id = await ok.delivery_id()
    ok.fence = purging_fence

    outcome = await ok.service().deliver(ok.ns, delivery_id)

    assert outcome is DeliveryOutcome.SKIPPED
    assert ok.deliveries.rows[delivery_id].attempt == 0


async def test_concurrent_duplicate_run_does_not_double_record(ok: Rig) -> None:
    delivery_id = await ok.delivery_id()
    ok.deliveries.reject_next_record = True

    outcome = await ok.service().deliver(ok.ns, delivery_id)

    assert outcome is DeliveryOutcome.SKIPPED
    assert ok.deliveries.rows[delivery_id].attempt == 0


@pytest.mark.parametrize("field", ["url", "secret"])
async def test_removed_webhook_config_gives_up_without_sending(field: str) -> None:
    rig = Rig(script=[200])
    delivery_id = await rig.delivery_id()
    setattr(rig.clients, field, None)

    outcome = await rig.service().deliver(rig.ns, delivery_id)

    assert outcome is DeliveryOutcome.GAVE_UP
    assert rig.sender.posts == []
    assert rig.deliveries.rows[delivery_id].status == WebhookDeliveryStatus.FAILED.value


async def test_logs_carry_the_host_but_never_the_url_or_secret(ok: Rig) -> None:
    with structlog.testing.capture_logs() as logs:
        await ok.service().deliver(ok.ns, await ok.delivery_id())

    text = repr(logs)
    assert "hooks.example.com" in text
    assert "SIGNING_KEY-TOKEN" not in text
    assert SIGNING_KEY not in text


@pytest.mark.parametrize("reason", [SendFailure.URL_REJECTED, SendFailure.BLOCKED])
async def test_rejected_or_blocked_target_fails_permanently_without_retry(
    reason: SendFailure,
) -> None:
    rig = Rig(script=[WebhookSendFailed(reason)])
    delivery_id = await rig.delivery_id()

    outcome = await rig.service().deliver(rig.ns, delivery_id)

    row = rig.deliveries.rows[delivery_id]
    assert outcome is DeliveryOutcome.GAVE_UP
    assert (row.status, row.attempt) == ("failed", 1)


def test_prepared_repr_hides_the_url_and_the_secret_envelope() -> None:
    from qumind.core.jobs.webhooks import _Prepared

    prepared = _Prepared(
        delivery=None,  # type: ignore[arg-type]
        job=None,  # type: ignore[arg-type]
        namespace_key="ns",
        usage=None,  # type: ignore[arg-type]
        url=URL,
        envelope=b"ENVELOPE-BYTES",
        client_app_id=uuid.uuid4(),
    )

    text = repr(prepared)

    assert "SECRET-TOKEN" not in text
    assert "ENVELOPE-BYTES" not in text
    assert "hooks.example.com" not in text
