"""Usage ledger data access. Insert and read only: the app role has no UPDATE or DELETE.

Takes a session from the unit of work; never opens transactions. Every method names the
owning ``namespace_id`` and filters by it, in addition to RLS.
"""

import uuid
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.metering.errors import InvalidUsageSource
from qumind.core.metering.models import UsageEvent, UsageSource
from qumind.core.metering.schemas import (
    AttemptUsageSummary,
    IndexingUsage,
    JobUsage,
    JobUsageSummary,
    RequestUsage,
    RoleUsageSummary,
    UsageSourceRef,
)
from qumind.core.usage_types import ModelCallUsage


class UsageRepo:
    async def insert(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        source: UsageSourceRef,
        usage: ModelCallUsage,
        *,
        cost_micros: int,
        currency: str,
    ) -> None:
        if source.namespace_id != namespace_id:
            msg = "usage source belongs to another namespace"
            raise InvalidUsageSource(msg)
        event = UsageEvent(
            namespace_id=namespace_id,
            **_source_columns(source),
            role=usage.role.value,
            model=usage.model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            duration_ms=usage.duration_ms,
            cost_micros=cost_micros,
            currency=currency,
            outcome=usage.outcome,
            has_server_usage=usage.has_server_usage,
            estimated_input_tokens=usage.estimated_input_tokens,
        )
        session.add(event)
        await session.flush()

    async def summarize_job(
        self, session: AsyncSession, namespace_id: uuid.UUID, job_id: uuid.UUID
    ) -> JobUsageSummary:
        """Aggregate every attempt of a job by role and currency (sums are bigint/numeric)."""
        e = UsageEvent
        stmt = (
            select(
                e.role,
                e.currency,
                e.outcome,
                func.count().label("attempts"),
                func.coalesce(func.sum(e.input_tokens), 0).label("input_tokens"),
                func.coalesce(func.sum(e.output_tokens), 0).label("output_tokens"),
                func.coalesce(func.sum(e.estimated_input_tokens), 0).label("estimated"),
                func.coalesce(func.sum(e.duration_ms), 0).label("duration_ms"),
                func.coalesce(func.sum(e.cost_micros), 0).label("cost_micros"),
            )
            .where(e.namespace_id == namespace_id, e.job_id == job_id)
            .group_by(e.role, e.currency, e.outcome)
            .order_by(e.role, e.currency, e.outcome)
        )
        rows = (await session.execute(stmt)).all()
        acc: dict[tuple[str, str], dict[str, Any]] = {}
        for row in rows:
            tot = acc.setdefault(
                (row.role, row.currency),
                {
                    "attempts": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "estimated_input_tokens": 0,
                    "duration_ms": 0,
                    "cost_micros": 0,
                    "outcome_counts": {},
                },
            )
            tot["attempts"] += int(row.attempts)
            tot["input_tokens"] += int(row.input_tokens)
            tot["output_tokens"] += int(row.output_tokens)
            tot["estimated_input_tokens"] += int(row.estimated)
            tot["duration_ms"] += int(row.duration_ms)
            tot["cost_micros"] += int(row.cost_micros)
            tot["outcome_counts"][row.outcome] = int(row.attempts)
        merged = tuple(
            RoleUsageSummary(role=role, currency=currency, **tot)
            for (role, currency), tot in acc.items()
        )
        by_attempt = await self._summarize_attempts(session, namespace_id, job_id)
        return JobUsageSummary(job_id=job_id, by_role=merged, by_attempt=by_attempt)

    async def _summarize_attempts(
        self, session: AsyncSession, namespace_id: uuid.UUID, job_id: uuid.UUID
    ) -> tuple[AttemptUsageSummary, ...]:
        """One entry per job attempt that made model calls, oldest attempt first."""
        e = UsageEvent
        stmt = (
            select(
                e.job_attempt,
                e.currency,
                func.count().label("calls"),
                func.coalesce(func.sum(e.input_tokens), 0).label("input_tokens"),
                func.coalesce(func.sum(e.output_tokens), 0).label("output_tokens"),
                func.coalesce(func.sum(e.estimated_input_tokens), 0).label("estimated"),
                func.coalesce(func.sum(e.duration_ms), 0).label("duration_ms"),
                func.coalesce(func.sum(e.cost_micros), 0).label("cost_micros"),
            )
            .where(e.namespace_id == namespace_id, e.job_id == job_id)
            .group_by(e.job_attempt, e.currency)
            .order_by(e.job_attempt, e.currency)
        )
        acc: dict[int, dict[str, Any]] = {}
        for row in (await session.execute(stmt)).all():
            tot = acc.setdefault(
                int(row.job_attempt),
                {
                    "model_calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "estimated_input_tokens": 0,
                    "duration_ms": 0,
                    "cost_micros_by_currency": {},
                },
            )
            tot["model_calls"] += int(row.calls)
            tot["input_tokens"] += int(row.input_tokens)
            tot["output_tokens"] += int(row.output_tokens)
            tot["estimated_input_tokens"] += int(row.estimated)
            tot["duration_ms"] += int(row.duration_ms)
            tot["cost_micros_by_currency"][row.currency] = int(row.cost_micros)
        return tuple(AttemptUsageSummary(job_attempt=n, **tot) for n, tot in acc.items())


def _source_columns(source: UsageSourceRef) -> dict[str, object]:
    match source:
        case JobUsage():
            return {
                "source": UsageSource.JOB,
                "job_id": source.job_id,
                "job_attempt": source.job_attempt,
            }
        case IndexingUsage():
            return {
                "source": UsageSource.INDEXING,
                "document_id": source.document_id,
                "document_key": source.document_key,
                "collection_key": source.collection_key,
            }
        case RequestUsage():
            return {
                "source": UsageSource.REQUEST,
                "request_id": source.request_id,
            }
