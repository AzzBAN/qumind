"""Webhook scheduling and delivery (spec §6.7, A5, D17, D30; plan P1-43).

* ``WebhookScheduler.schedule`` runs inside the transaction that moves a job to ``succeeded``
  or ``failed`` (``JobService``), so a delivery row exists exactly when the terminal write
  committed. No row for a client app without a webhook URL and secret, and none for
  ``cancelled`` jobs (purge, D17): ``JobService`` never calls it for those.
* ``WebhookDeliveryService.deliver`` is what the ``deliver_webhook`` task runs. The database is
  the source of truth: a repeat run after the delivery finished is a no-op. One attempt reads
  everything in one short transaction, sends outside any transaction, then records the result
  with a compare-and-set on the attempt number behind the namespace write fence. A failed
  attempt is rescheduled with exponential backoff (``next_attempt_at``; the sweeper
  re-enqueues due rows) until ``max_attempts``, then the delivery is ``failed``. A 3xx or
  non-2xx answer, a timeout, and a refused or unreachable target all count as a failed attempt.
* The signing secret is decrypted per attempt and never logged; logs carry the host only.
"""

import random
import uuid
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Final, Protocol
from urllib.parse import urlparse

from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.auth.errors import SecretDecryptionError
from qumind.core.auth.repo import AuthRepo
from qumind.core.auth.schemas import ClientApp
from qumind.core.auth.secrets import decrypt_secret
from qumind.core.config import WebhookSettings
from qumind.core.db.rls import RlsContext
from qumind.core.jobs.models import Job, JobStatus, WebhookDelivery, WebhookDeliveryStatus
from qumind.core.jobs.repo import JobRepo
from qumind.core.jobs.tasks import RetryDelays
from qumind.core.jobs.webhook_repo import WebhookDeliveryRepo
from qumind.core.jobs.webhook_schemas import WEBHOOK_EVENT, WEBHOOK_VERSION, WebhookPayloadV1
from qumind.core.jobs.webhook_sender import SendFailure, WebhookSender, WebhookSendFailed
from qumind.core.jobs.webhook_signing import SIGNATURE_HEADER, TIMESTAMP_HEADER, sign_payload
from qumind.core.metering.report import JobUsageReport, build_job_usage_report
from qumind.core.metering.schemas import JobUsageSummary
from qumind.core.observability import get_logger
from qumind.core.tenancy.errors import NamespacePurging
from qumind.core.tenancy.models import Namespace, NamespaceStatus
from qumind.core.tenancy.repo import NamespaceRepo
from qumind.core.tenancy.service import acquire_write_fence

__all__ = [
    "DeliveryOutcome",
    "WebhookDeliveryService",
    "WebhookScheduler",
]

_log = get_logger(__name__)

HTTP_SUCCESS_MIN: Final = 200
HTTP_SUCCESS_MAX: Final = 299
_NOTIFY_STATUSES: Final = frozenset({JobStatus.SUCCEEDED, JobStatus.FAILED})

_PERMANENT_SEND_FAILURES: Final = frozenset({SendFailure.URL_REJECTED, SendFailure.BLOCKED})

type NamespaceLock = Callable[[AsyncSession, uuid.UUID], Awaitable[None]]


class UnitOfWork(Protocol):
    def unit_of_work(self, context: RlsContext) -> AbstractAsyncContextManager[AsyncSession]: ...


class DeliveryStore(Protocol):
    async def insert(
        self, session: AsyncSession, namespace_id: uuid.UUID, job_id: uuid.UUID
    ) -> WebhookDelivery: ...

    async def get(
        self, session: AsyncSession, namespace_id: uuid.UUID, delivery_id: uuid.UUID
    ) -> WebhookDelivery | None: ...

    async def record_attempt(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        delivery_id: uuid.UUID,
        *,
        expected_attempt: int,
        attempt: int,
        status: WebhookDeliveryStatus,
        response_code: int | None,
        next_attempt_at: datetime | None,
    ) -> bool: ...


class ClientAppSource(Protocol):
    """Satisfied by ``AuthRepo`` (control-plane tables, read-only for the app role)."""

    async def get_client_app(self, client_app_id: uuid.UUID) -> ClientApp | None: ...
    async def get_webhook_secret_envelope(self, client_app_id: uuid.UUID) -> bytes | None: ...


class JobReader(Protocol):
    async def get_by_id(
        self, session: AsyncSession, namespace_id: uuid.UUID, job_id: uuid.UUID
    ) -> Job | None: ...


class NamespaceReader(Protocol):
    async def get_by_id(
        self, session: AsyncSession, client_app_id: uuid.UUID, namespace_id: uuid.UUID
    ) -> Namespace | None: ...


class UsageReader(Protocol):
    """Satisfied by ``MeteringService``."""

    async def summarize_job(
        self, session: AsyncSession, namespace_id: uuid.UUID, job_id: uuid.UUID
    ) -> JobUsageSummary: ...


type ClientAppSourceFactory = Callable[[AsyncSession], ClientAppSource]


def notifies(status: JobStatus) -> bool:
    """Only ``succeeded`` and ``failed`` jobs are announced; ``cancelled`` never is (D17)."""
    return status in _NOTIFY_STATUSES


class WebhookScheduler:
    """Creates the pending delivery row inside the job's terminal write transaction."""

    def __init__(
        self,
        deliveries: DeliveryStore | None = None,
        clients: ClientAppSourceFactory = AuthRepo,
    ) -> None:
        self._deliveries: DeliveryStore = deliveries or WebhookDeliveryRepo()
        self._clients = clients

    async def schedule(
        self,
        session: AsyncSession,
        *,
        namespace_id: uuid.UUID,
        client_app_id: uuid.UUID,
        job_id: uuid.UUID,
    ) -> uuid.UUID | None:
        """The new delivery's id, or ``None`` when the client app has no webhook configured."""
        app = await self._clients(session).get_client_app(client_app_id)
        if app is None or not app.webhook_url or not app.has_webhook_secret:
            return None
        row = await self._deliveries.insert(session, namespace_id, job_id)
        return row.id


class DeliveryOutcome(StrEnum):
    DELIVERED = "delivered"
    RETRY_SCHEDULED = "retry_scheduled"
    GAVE_UP = "gave_up"
    SKIPPED = "skipped"  # finished, missing, purging, or another run recorded this attempt


@dataclass(frozen=True, slots=True)
class _Prepared:
    """Everything one attempt needs, read before the send; the secret is kept out of ``repr``."""

    delivery: WebhookDelivery
    job: Job
    namespace_key: str
    usage: JobUsageReport
    url: str | None = field(repr=False)
    envelope: bytes | None = field(repr=False)
    client_app_id: uuid.UUID


@dataclass(frozen=True, slots=True)
class _Attempt:
    status_code: int | None
    is_permanent_failure: bool = False

    @property
    def is_delivered(self) -> bool:
        code = self.status_code
        return code is not None and HTTP_SUCCESS_MIN <= code <= HTTP_SUCCESS_MAX


def _host(url: str) -> str | None:
    return urlparse(url).hostname


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _jitter(delay_s: float) -> float:
    value: float = random.uniform(0.0, delay_s * 0.25)  # noqa: S311  # backoff jitter
    return value


class WebhookDeliveryService:
    def __init__(
        self,
        *,
        db: UnitOfWork,
        sender: WebhookSender,
        settings: WebhookSettings,
        encryption_key: SecretStr,
        usage: UsageReader,
        deliveries: DeliveryStore | None = None,
        jobs: JobReader | None = None,
        namespaces: NamespaceReader | None = None,
        clients: ClientAppSourceFactory = AuthRepo,
        fence: NamespaceLock = acquire_write_fence,
        clock: Callable[[], datetime] = _utc_now,
        jitter: Callable[[float], float] = _jitter,
    ) -> None:
        self._db = db
        self._sender = sender
        self._settings = settings
        self._key = encryption_key
        self._usage = usage
        self._deliveries: DeliveryStore = deliveries or WebhookDeliveryRepo()
        self._jobs: JobReader = jobs or JobRepo()
        self._namespaces: NamespaceReader = namespaces or NamespaceRepo()
        self._clients = clients
        self._fence = fence
        self._clock = clock
        self._delays = RetryDelays(
            base_s=settings.retry_base_s, max_s=settings.retry_max_s, jitter=jitter
        )

    async def deliver(self, namespace_id: uuid.UUID, delivery_id: uuid.UUID) -> DeliveryOutcome:
        """Run one attempt. Never raises for a failed attempt: the row records it."""
        prepared = await self._prepare(namespace_id, delivery_id)
        if prepared is None:
            return DeliveryOutcome.SKIPPED
        attempt = await self._send(prepared)
        return await self._record(namespace_id, prepared, attempt)

    async def _prepare(self, namespace_id: uuid.UUID, delivery_id: uuid.UUID) -> _Prepared | None:
        async with self._db.unit_of_work(RlsContext(namespace_id=namespace_id)) as session:
            delivery = await self._deliveries.get(session, namespace_id, delivery_id)
            if delivery is None or delivery.status != WebhookDeliveryStatus.PENDING.value:
                return None
            job = await self._jobs.get_by_id(session, namespace_id, delivery.job_id)
            if job is None:
                return None
            namespace = await self._namespaces.get_by_id(session, job.client_app_id, namespace_id)
            if namespace is None or namespace.status == NamespaceStatus.PURGING:
                _log.info("webhook_skipped_namespace_purging", delivery_id=str(delivery_id))
                return None
            clients = self._clients(session)
            app = await clients.get_client_app(job.client_app_id)
            envelope = await clients.get_webhook_secret_envelope(job.client_app_id)
            summary = await self._usage.summarize_job(session, namespace_id, job.id)
        return _Prepared(
            delivery=delivery,
            job=job,
            namespace_key=namespace.external_key,
            usage=build_job_usage_report(summary),
            url=app.webhook_url if app is not None else None,
            envelope=envelope,
            client_app_id=job.client_app_id,
        )

    def _payload(self, prepared: _Prepared) -> WebhookPayloadV1:
        job = prepared.job
        succeeded = job.status == JobStatus.SUCCEEDED.value
        return WebhookPayloadV1(
            event=WEBHOOK_EVENT,
            version=WEBHOOK_VERSION,
            delivery_id=prepared.delivery.id,
            job_id=job.id,
            namespace=prepared.namespace_key,
            pipeline=job.pipeline,
            status="succeeded" if succeeded else "failed",
            output=job.output,
            error=job.error,
            usage=prepared.usage,
            occurred_at=job.finished_at or job.updated_at,
        )

    async def _send(self, prepared: _Prepared) -> _Attempt:
        delivery_id = str(prepared.delivery.id)
        if not prepared.url or prepared.envelope is None:
            _log.warning("webhook_not_configured", delivery_id=delivery_id)
            return _Attempt(None, is_permanent_failure=True)
        host = _host(prepared.url)
        try:
            secret = decrypt_secret(prepared.envelope, self._key, prepared.client_app_id.bytes)
        except SecretDecryptionError:
            _log.error("webhook_secret_undecryptable", delivery_id=delivery_id, host=host)
            return _Attempt(None)
        body = self._payload(prepared).model_dump_json().encode()
        timestamp = int(self._clock().timestamp())
        headers = {
            TIMESTAMP_HEADER: str(timestamp),
            SIGNATURE_HEADER: sign_payload(secret, timestamp, body),
        }
        try:
            status = await self._sender.post(prepared.url, body=body, headers=headers)
        except WebhookSendFailed as error:
            _log.warning(
                "webhook_attempt_failed",
                delivery_id=delivery_id,
                host=host,
                attempt=prepared.delivery.attempt + 1,
                reason=error.reason.value,
            )
            # A target the policy refuses will not become acceptable by retrying.
            return _Attempt(None, is_permanent_failure=error.reason in _PERMANENT_SEND_FAILURES)
        _log.info(
            "webhook_attempt_answered",
            delivery_id=delivery_id,
            host=host,
            attempt=prepared.delivery.attempt + 1,
            status_code=status,
        )
        return _Attempt(status)

    async def _record(
        self, namespace_id: uuid.UUID, prepared: _Prepared, attempt: _Attempt
    ) -> DeliveryOutcome:
        delivery = prepared.delivery
        number = delivery.attempt + 1
        if attempt.is_delivered:
            status, outcome, due = WebhookDeliveryStatus.SUCCEEDED, DeliveryOutcome.DELIVERED, None
        elif attempt.is_permanent_failure or number >= self._settings.max_attempts:
            status, outcome, due = WebhookDeliveryStatus.FAILED, DeliveryOutcome.GAVE_UP, None
        else:
            delay = timedelta(seconds=self._delays.for_attempt(number))
            status = WebhookDeliveryStatus.PENDING
            outcome, due = DeliveryOutcome.RETRY_SCHEDULED, self._clock() + delay
        try:
            async with self._db.unit_of_work(RlsContext(namespace_id=namespace_id)) as session:
                await self._fence(session, namespace_id)
                recorded = await self._deliveries.record_attempt(
                    session,
                    namespace_id,
                    delivery.id,
                    expected_attempt=delivery.attempt,
                    attempt=number,
                    status=status,
                    response_code=attempt.status_code,
                    next_attempt_at=due,
                )
        except NamespacePurging:
            _log.info("webhook_result_dropped_namespace_purging", delivery_id=str(delivery.id))
            return DeliveryOutcome.SKIPPED
        if not recorded:
            return DeliveryOutcome.SKIPPED
        if outcome is DeliveryOutcome.GAVE_UP:
            _log.warning("webhook_gave_up", delivery_id=str(delivery.id), attempts=number)
        return outcome
