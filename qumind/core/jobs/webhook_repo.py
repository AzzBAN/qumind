"""``webhook_delivery`` data access. Takes a session from the unit of work.

Every method takes ``namespace_id`` and filters by it, in addition to RLS. The app role may
only UPDATE ``attempt, status, response_code, next_attempt_at, updated_at`` and cannot
DELETE (migration 0008), so no method here does either.
"""

import uuid
from datetime import datetime

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.jobs.models import WebhookDelivery, WebhookDeliveryStatus

__all__ = ["WebhookDeliveryRepo"]


class WebhookDeliveryRepo:
    async def insert(
        self, session: AsyncSession, namespace_id: uuid.UUID, job_id: uuid.UUID
    ) -> WebhookDelivery:
        """A ``pending`` delivery, due now."""
        row = WebhookDelivery(namespace_id=namespace_id, job_id=job_id)
        session.add(row)
        await session.flush()
        return row

    async def get(
        self, session: AsyncSession, namespace_id: uuid.UUID, delivery_id: uuid.UUID
    ) -> WebhookDelivery | None:
        stmt = select(WebhookDelivery).where(
            WebhookDelivery.namespace_id == namespace_id, WebhookDelivery.id == delivery_id
        )
        return (await session.execute(stmt)).scalar_one_or_none()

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
        """Compare-and-set one attempt's result; ``False`` when the row is missing, not
        ``pending`` any more, or another run already recorded this attempt.

        ``next_attempt_at`` is left alone when ``None`` (a finished delivery).
        """
        values: dict[str, object] = {
            "attempt": attempt,
            "status": status.value,
            "response_code": response_code,
            "updated_at": func.now(),
        }
        if next_attempt_at is not None:
            values["next_attempt_at"] = next_attempt_at
        stmt = (
            update(WebhookDelivery)
            .where(
                WebhookDelivery.namespace_id == namespace_id,
                WebhookDelivery.id == delivery_id,
                WebhookDelivery.status == WebhookDeliveryStatus.PENDING.value,
                WebhookDelivery.attempt == expected_attempt,
            )
            .values(**values)
            .returning(WebhookDelivery.id)
            .execution_options(synchronize_session=False)
        )
        return (await session.execute(stmt)).scalar_one_or_none() is not None
