"""Task bodies and their retry policy (spec §6.5, §6.7, §7; D28, D29).

The worker's task functions only translate the queue's call into one of these methods, so the
rules live here, in ``core``, and are testable without a queue:

* ``ModelUnavailable`` (index) and ``FetchTransient`` (fetch) are retried until the final
  attempt (``max_attempts``, ``attempt`` is 1-based), where the services park the failure
  themselves. A retry is requested with ``RetryTask``, deferred by exponential backoff with
  jitter (``RetryDelays``).
* ``NamespacePurging`` is terminal: no retry, no write.
* ``ModelRequestRejected`` is a deployment fault (the services park content rejections): the
  task fails loudly without retry and the document stays ``pending`` for the sweeper.
"""

import uuid
from collections.abc import Mapping
from typing import Protocol

from qumind.core.documents.cleanup import CleanupOutcome
from qumind.core.errors import ConfigurationError, QumindError
from qumind.core.ingestion.errors import FetchTransient
from qumind.core.ingestion.service import IndexResult
from qumind.core.ingestion.source_fetch import FetchResult
from qumind.core.jobs.runner import RunOutcome
from qumind.core.jobs.sweeper import SweepReport
from qumind.core.jobs.tasks import RetryDelays, RetryTask
from qumind.core.jobs.webhooks import DeliveryOutcome
from qumind.core.llm.errors import ModelRequestRejected, ModelUnavailable
from qumind.core.observability import bind_context, get_logger, unbind_context
from qumind.core.tenancy.errors import NamespacePurging
from qumind.core.tenancy.purge import PurgeDeferred

__all__ = ["InvalidTaskArguments", "TaskHandlers"]

_log = get_logger(__name__)


class InvalidTaskArguments(QumindError):  # noqa: N818  # name mirrors its stable code
    code = "invalid_task_arguments"
    default_message = "The task arguments are invalid"


class Indexer(Protocol):
    async def index_document(
        self,
        namespace_id: uuid.UUID,
        document_id: uuid.UUID,
        expected_hash: str,
        *,
        is_final_attempt: bool = True,
    ) -> IndexResult: ...


class Fetcher(Protocol):
    async def fetch_source(
        self, namespace_id: uuid.UUID, file_id: uuid.UUID, *, is_final_attempt: bool = True
    ) -> FetchResult: ...


class Cleaner(Protocol):
    async def delete_stored_files(
        self, namespace_id: uuid.UUID, storage_deletion_id: uuid.UUID
    ) -> CleanupOutcome: ...


class JobRunning(Protocol):
    async def run(self, namespace_id: uuid.UUID, job_id: uuid.UUID) -> RunOutcome: ...


class WebhookDelivering(Protocol):
    async def deliver(self, namespace_id: uuid.UUID, delivery_id: uuid.UUID) -> DeliveryOutcome: ...


class Purging(Protocol):
    """Satisfied by ``PurgeService``; raises ``PurgeDeferred`` when it has to wait."""

    async def purge(self, client_app_id: uuid.UUID, namespace_id: uuid.UUID) -> None: ...


class Sweeping(Protocol):
    async def sweep(self) -> SweepReport: ...


def _uuid(args: Mapping[str, str], key: str) -> uuid.UUID:
    try:
        return uuid.UUID(args[key])
    except (KeyError, ValueError) as error:
        raise InvalidTaskArguments(data={"argument": key}) from error


class TaskHandlers:
    def __init__(
        self,
        *,
        indexing: Indexer,
        fetches: Fetcher,
        cleanup: Cleaner,
        jobs: JobRunning,
        sweeper: Sweeping,
        max_attempts: int,
        retry_delays: RetryDelays,
        webhooks: WebhookDelivering | None = None,
        purges: Purging | None = None,
    ) -> None:
        self._indexing = indexing
        self._fetches = fetches
        self._cleanup = cleanup
        self._jobs = jobs
        self._sweeper = sweeper
        self._max_attempts = max_attempts
        self._retry_delays = retry_delays
        self._webhooks = webhooks
        self._purges = purges

    def _is_final(self, attempt: int) -> bool:
        return attempt >= self._max_attempts

    async def index_document(self, args: Mapping[str, str], *, attempt: int) -> None:
        namespace_id = _uuid(args, "namespace_id")
        document_id = _uuid(args, "document_id")
        expected_hash = args.get("expected_hash")
        if not expected_hash:
            raise InvalidTaskArguments(data={"argument": "expected_hash"})
        bind_context(namespace_id=str(namespace_id))
        try:
            await self._indexing.index_document(
                namespace_id,
                document_id,
                expected_hash,
                is_final_attempt=self._is_final(attempt),
            )
        except ModelUnavailable as error:
            raise RetryTask(
                self._retry_delays.for_attempt(attempt)
            ) from error  # not on the last try
        except NamespacePurging:
            _log.info("index_aborted_namespace_purging", document_id=str(document_id))
        except ModelRequestRejected as error:
            _log.error(  # the exception is re-raised for the queue to record
                "index_rejected_by_model_server",
                document_id=str(document_id),
                status_code=error.status_code,
            )
            raise
        finally:
            unbind_context("namespace_id")

    async def fetch_file(self, args: Mapping[str, str], *, attempt: int) -> None:
        namespace_id = _uuid(args, "namespace_id")
        file_id = _uuid(args, "file_id")
        bind_context(namespace_id=str(namespace_id))
        try:
            await self._fetches.fetch_source(
                namespace_id, file_id, is_final_attempt=self._is_final(attempt)
            )
        except FetchTransient as error:
            raise RetryTask(
                self._retry_delays.for_attempt(attempt)
            ) from error  # not on the last try
        except NamespacePurging:
            _log.info("fetch_aborted_namespace_purging", file_id=str(file_id))
        finally:
            unbind_context("namespace_id")

    async def delete_stored_files(self, args: Mapping[str, str]) -> None:
        namespace_id = _uuid(args, "namespace_id")
        deletion_id = _uuid(args, "storage_deletion_id")
        await self._cleanup.delete_stored_files(namespace_id, deletion_id)

    async def run_job(self, args: Mapping[str, str]) -> None:
        namespace_id = _uuid(args, "namespace_id")
        job_id = _uuid(args, "job_id")
        bind_context(namespace_id=str(namespace_id), job_id=str(job_id))
        try:
            await self._jobs.run(namespace_id, job_id)
        finally:
            unbind_context("namespace_id", "job_id")

    async def deliver_webhook(self, args: Mapping[str, str]) -> None:
        """One delivery attempt. Retries are scheduled in the database (``next_attempt_at``)
        and picked up by the sweeper, so this never asks the queue for a retry."""
        if self._webhooks is None:
            raise ConfigurationError
        namespace_id = _uuid(args, "namespace_id")
        delivery_id = _uuid(args, "delivery_id")
        bind_context(namespace_id=str(namespace_id))
        try:
            outcome = await self._webhooks.deliver(namespace_id, delivery_id)
            _log.info("webhook_delivery_run", delivery_id=str(delivery_id), outcome=outcome.value)
        finally:
            unbind_context("namespace_id")

    async def purge_namespace(self, args: Mapping[str, str]) -> None:
        """Run the namespace purge; a wait (running jobs, busy row, storage down) is a retry."""
        if self._purges is None:
            raise ConfigurationError
        client_app_id = _uuid(args, "client_app_id")
        namespace_id = _uuid(args, "namespace_id")
        bind_context(namespace_id=str(namespace_id))
        try:
            await self._purges.purge(client_app_id, namespace_id)
        except PurgeDeferred as deferred:
            raise RetryTask(deferred.defer_s) from deferred
        finally:
            unbind_context("namespace_id")

    async def sweep(self) -> SweepReport:
        return await self._sweeper.sweep()
