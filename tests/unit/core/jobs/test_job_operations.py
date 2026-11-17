"""``JobOperations`` hides internal ``cancelled`` jobs behind 404 (spec §6.3)."""

import uuid
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any, cast

import pytest

from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.jobs.commands import JobCommands
from qumind.core.jobs.errors import JobNotFound
from qumind.core.jobs.models import JobStatus
from qumind.core.jobs.operations import JobOperations
from qumind.core.jobs.schemas import JobRead, SubmitResult
from qumind.core.metering.schemas import JobUsageSummary
from qumind.core.tenancy.errors import NamespaceNotFound
from qumind.core.tenancy.models import NamespaceStatus
from qumind.core.tenancy.schemas import NamespaceRead

APP = uuid.uuid4()
NOW = datetime(2026, 11, 17, tzinfo=UTC)
NAMESPACE = NamespaceRead(
    id=uuid.uuid4(),
    client_app_id=APP,
    external_key="ns",
    status=NamespaceStatus.ACTIVE,
    created_at=NOW,
)


class FakeSession:
    async def execute(self, *args: object, **kwargs: object) -> None:
        return None


class FakeDatabase:
    @asynccontextmanager
    async def unit_of_work(self, context: RlsContext) -> AsyncIterator[FakeSession]:
        yield FakeSession()


class FakeNamespaces:
    async def get_by_external_key(
        self, session: object, client_app_id: uuid.UUID, key: str
    ) -> NamespaceRead:
        return NAMESPACE


def _job(status: JobStatus) -> JobRead:
    return JobRead(
        id=uuid.uuid4(),
        namespace_id=NAMESPACE.id,
        pipeline="echo",
        idempotency_key="k",
        status=status,
        input={},
        attempts=0,
        created_at=NOW,
        updated_at=NOW,
    )


class FakeRepo:
    def __init__(self, job: JobRead | None) -> None:
        self.job = job

    async def get_by_id(self, session: object, namespace_id: uuid.UUID, job_id: uuid.UUID) -> Any:
        return self.job


class FakeUsage:
    async def summarize_job(
        self, session: object, namespace_id: uuid.UUID, job_id: uuid.UUID
    ) -> JobUsageSummary:
        return JobUsageSummary(job_id=job_id, by_role=())


class FakeSubmitter:
    def __init__(self, result: SubmitResult) -> None:
        self.result = result

    async def submit(
        self,
        namespace: NamespaceRead,
        *,
        pipeline: str,
        idempotency_key: str,
        job_input: Mapping[str, Any],
    ) -> SubmitResult:
        return self.result


class NullQueue:
    async def enqueue(self, *args: object, **kwargs: object) -> None:
        return None


def _operations(job: JobRead | None, *, duplicate: bool = True) -> JobOperations:
    commands = JobCommands(
        FakeSubmitter(SubmitResult(job, is_duplicate=duplicate)) if job else cast(Any, None),
        cast(Any, NullQueue()),
    )
    return JobOperations(
        cast(Database, FakeDatabase()),
        commands,
        FakeUsage(),
        namespaces=cast(Any, FakeNamespaces()),
        repo=cast(Any, FakeRepo(job)),
    )


async def test_get_cancelled_job_raises_namespace_not_found() -> None:
    job = _job(JobStatus.CANCELLED)

    with pytest.raises(NamespaceNotFound):
        await _operations(job).get(APP, "ns", job.id)


async def test_get_missing_job_raises_job_not_found() -> None:
    with pytest.raises(JobNotFound):
        await _operations(None).get(APP, "ns", uuid.uuid4())


async def test_get_running_job_is_returned() -> None:
    job = _job(JobStatus.RUNNING)

    detail = await _operations(job).get(APP, "ns", job.id)

    assert detail.job.status is JobStatus.RUNNING


async def test_duplicate_submit_of_cancelled_job_raises_namespace_not_found() -> None:
    job = _job(JobStatus.CANCELLED)

    with pytest.raises(NamespaceNotFound):
        await _operations(job, duplicate=True).submit(
            APP, "ns", pipeline="echo", idempotency_key="k", job_input={}
        )


async def test_duplicate_submit_of_active_job_is_returned() -> None:
    job = _job(JobStatus.QUEUED)

    result = await _operations(job, duplicate=True).submit(
        APP, "ns", pipeline="echo", idempotency_key="k", job_input={}
    )

    assert result.is_duplicate
    assert result.job.id == job.id
