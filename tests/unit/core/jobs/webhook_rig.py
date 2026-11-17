"""In-memory collaborators for webhook scheduling and delivery unit tests."""

import base64
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any, cast
from unittest.mock import MagicMock

from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.auth.schemas import ClientApp as ClientAppRead
from qumind.core.auth.secrets import encrypt_secret
from qumind.core.db.rls import RlsContext
from qumind.core.jobs.models import Job, WebhookDelivery, WebhookDeliveryStatus
from qumind.core.metering.schemas import JobUsageSummary
from qumind.core.tenancy.errors import NamespacePurging
from qumind.core.tenancy.models import Namespace, NamespaceStatus

ENCRYPTION_KEY = SecretStr(base64.urlsafe_b64encode(b"k" * 32).decode())
SIGNING_KEY = "client-webhook-secret"
URL = "https://hooks.example.com/in?token=SIGNING_KEY-TOKEN"
NOW = datetime(2026, 11, 17, 12, 0, tzinfo=UTC)


class FakeDb:
    def __init__(self) -> None:
        self.contexts: list[RlsContext] = []

    @asynccontextmanager
    async def unit_of_work(self, context: RlsContext) -> AsyncIterator[AsyncSession]:
        self.contexts.append(context)
        yield cast(AsyncSession, MagicMock())


class FakeDeliveries:
    def __init__(self) -> None:
        self.rows: dict[uuid.UUID, WebhookDelivery] = {}
        self.reject_next_record = False

    async def insert(
        self, session: AsyncSession, namespace_id: uuid.UUID, job_id: uuid.UUID
    ) -> WebhookDelivery:
        row = WebhookDelivery(
            id=uuid.uuid4(),
            namespace_id=namespace_id,
            job_id=job_id,
            attempt=0,
            status=WebhookDeliveryStatus.PENDING.value,
            response_code=None,
            next_attempt_at=NOW,
        )
        self.rows[row.id] = row
        return row

    async def get(
        self, session: AsyncSession, namespace_id: uuid.UUID, delivery_id: uuid.UUID
    ) -> WebhookDelivery | None:
        row = self.rows.get(delivery_id)
        return row if row is not None and row.namespace_id == namespace_id else None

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
    ) -> bool:
        row = await self.get(session, namespace_id, delivery_id)
        if (
            self.reject_next_record
            or row is None
            or row.status != WebhookDeliveryStatus.PENDING.value
            or row.attempt != expected_attempt
        ):
            return False
        row.attempt, row.status, row.response_code = attempt, status.value, response_code
        row.next_attempt_at = next_attempt_at or row.next_attempt_at
        return True


class FakeClients:
    """``AuthRepo`` stand-in: one client app, configurable URL and secret."""

    def __init__(
        self, client_app_id: uuid.UUID, *, url: str | None = URL, secret: str | None = SIGNING_KEY
    ) -> None:
        self.client_app_id = client_app_id
        self.url = url
        self.secret = secret

    def __call__(self, session: AsyncSession) -> "FakeClients":
        return self

    async def get_client_app(self, client_app_id: uuid.UUID) -> ClientAppRead | None:
        if client_app_id != self.client_app_id:
            return None
        return ClientAppRead(
            id=client_app_id,
            name="app",
            webhook_url=self.url,
            has_webhook_secret=self.secret is not None,
            created_at=NOW,
        )

    async def get_webhook_secret_envelope(self, client_app_id: uuid.UUID) -> bytes | None:
        if client_app_id != self.client_app_id or self.secret is None:
            return None
        return encrypt_secret(self.secret, ENCRYPTION_KEY, client_app_id.bytes)


class FakeJobs:
    def __init__(self) -> None:
        self.rows: dict[uuid.UUID, Job] = {}

    def add(self, namespace_id: uuid.UUID, client_app_id: uuid.UUID, *, status: str) -> Job:
        failed = status == "failed"
        job = Job(
            id=uuid.uuid4(),
            namespace_id=namespace_id,
            client_app_id=client_app_id,
            pipeline="echo",
            idempotency_key="k",
            request_fingerprint="fp",
            status=status,
            input={},
            output=None if failed else {"chunk_ids": []},
            error={"code": "model_unavailable", "message": "m"} if failed else None,
            attempts=1,
            finished_at=NOW,
            created_at=NOW,
            updated_at=NOW,
        )
        self.rows[job.id] = job
        return job

    async def get_by_id(
        self, session: AsyncSession, namespace_id: uuid.UUID, job_id: uuid.UUID
    ) -> Job | None:
        job = self.rows.get(job_id)
        return job if job is not None and job.namespace_id == namespace_id else None


class FakeNamespaces:
    def __init__(self, namespace_id: uuid.UUID, client_app_id: uuid.UUID) -> None:
        self.row = Namespace(
            id=namespace_id,
            client_app_id=client_app_id,
            external_key="org-1",
            status=NamespaceStatus.ACTIVE,
            created_at=NOW,
        )

    async def get_by_id(
        self, session: AsyncSession, client_app_id: uuid.UUID, namespace_id: uuid.UUID
    ) -> Namespace | None:
        row = self.row
        return row if (row.client_app_id, row.id) == (client_app_id, namespace_id) else None


class FakeUsage:
    async def summarize_job(
        self, session: AsyncSession, namespace_id: uuid.UUID, job_id: uuid.UUID
    ) -> JobUsageSummary:
        return JobUsageSummary(job_id=job_id, by_role=())


async def allow_fence(session: AsyncSession, namespace_id: uuid.UUID) -> None:
    return None


async def purging_fence(session: AsyncSession, namespace_id: uuid.UUID) -> None:
    raise NamespacePurging


def any_value(value: Any) -> Any:  # keeps call sites readable
    return value
