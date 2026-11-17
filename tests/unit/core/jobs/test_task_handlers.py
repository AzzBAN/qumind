"""``TaskHandlers``: retry policy for index, fetch, and job tasks (spec §6.5, §7; D28, D29)."""

import uuid
from typing import Any

import pytest

from qumind.core.config import ModelRole
from qumind.core.documents.cleanup import CleanupOutcome
from qumind.core.ingestion.errors import FetchReason, FetchTransient
from qumind.core.ingestion.service import IndexOutcome, IndexResult
from qumind.core.ingestion.source_fetch import FetchOutcome, FetchResult
from qumind.core.jobs.handlers import InvalidTaskArguments, TaskHandlers
from qumind.core.jobs.runner import RunOutcome
from qumind.core.jobs.sweeper import SweepReport
from qumind.core.jobs.tasks import RetryDelays, RetryTask
from qumind.core.jobs.webhooks import DeliveryOutcome
from qumind.core.llm.errors import ModelRequestRejected, ModelUnavailable
from qumind.core.tenancy.errors import NamespacePurging
from qumind.core.tenancy.purge import PurgeDeferred

NS = uuid.uuid4()
DOC = uuid.uuid4()
MAX_ATTEMPTS = 3
DELAYS = RetryDelays(base_s=4.0, max_s=10.0, jitter=lambda _: 0.0)
INDEX_ARGS = {"namespace_id": str(NS), "document_id": str(DOC), "expected_hash": "h"}
FETCH_ARGS = {"namespace_id": str(NS), "file_id": str(DOC)}


class Indexer:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.finals: list[bool] = []

    async def index_document(
        self, ns: uuid.UUID, doc: uuid.UUID, expected: str, *, is_final_attempt: bool = True
    ) -> IndexResult:
        self.finals.append(is_final_attempt)
        if self.error is not None:
            raise self.error
        return IndexResult(IndexOutcome.INDEXED)


class Fetcher:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.finals: list[bool] = []

    async def fetch_source(
        self, ns: uuid.UUID, file_id: uuid.UUID, *, is_final_attempt: bool = True
    ) -> FetchResult:
        self.finals.append(is_final_attempt)
        if self.error is not None:
            raise self.error
        return FetchResult(FetchOutcome.STORED)


class Cleaner:
    def __init__(self) -> None:
        self.calls: list[tuple[uuid.UUID, uuid.UUID]] = []

    async def delete_stored_files(self, ns: uuid.UUID, deletion: uuid.UUID) -> CleanupOutcome:
        self.calls.append((ns, deletion))
        return CleanupOutcome.DELETED


class Jobs:
    async def run(self, ns: uuid.UUID, job: uuid.UUID) -> RunOutcome:
        return RunOutcome.SUCCEEDED


class Sweeper:
    async def sweep(self) -> SweepReport:
        return SweepReport()


class Webhooks:
    def __init__(self) -> None:
        self.calls: list[tuple[uuid.UUID, uuid.UUID]] = []

    async def deliver(self, ns: uuid.UUID, delivery: uuid.UUID) -> DeliveryOutcome:
        self.calls.append((ns, delivery))
        return DeliveryOutcome.DELIVERED


class Purger:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[uuid.UUID, uuid.UUID]] = []

    async def purge(self, client_app_id: uuid.UUID, namespace_id: uuid.UUID) -> None:
        self.calls.append((client_app_id, namespace_id))
        if self.error is not None:
            raise self.error


def _handlers(
    indexer: Indexer | None = None,
    fetcher: Fetcher | None = None,
    cleaner: Cleaner | None = None,
    webhooks: Webhooks | None = None,
    purger: Purger | None = None,
) -> TaskHandlers:
    return TaskHandlers(
        indexing=indexer or Indexer(),
        fetches=fetcher or Fetcher(),
        cleanup=cleaner or Cleaner(),
        jobs=Jobs(),
        sweeper=Sweeper(),
        max_attempts=MAX_ATTEMPTS,
        retry_delays=DELAYS,
        webhooks=webhooks or Webhooks(),
        purges=purger or Purger(),
    )


@pytest.mark.parametrize(("attempt", "is_final"), [(1, False), (2, False), (3, True), (4, True)])
async def test_index_passes_final_attempt_flag(attempt: int, is_final: bool) -> None:
    indexer = Indexer()

    await _handlers(indexer).index_document(INDEX_ARGS, attempt=attempt)

    assert indexer.finals == [is_final]


async def test_index_model_unavailable_asks_for_a_retry() -> None:
    handlers = _handlers(Indexer(ModelUnavailable(ModelRole.EMBEDDER, attempts=3)))

    with pytest.raises(RetryTask) as retry:
        await handlers.index_document(INDEX_ARGS, attempt=1)

    assert retry.value.defer_s == DELAYS.for_attempt(1)


async def test_index_namespace_purging_is_terminal_and_not_retried() -> None:
    indexer = Indexer(NamespacePurging())

    await _handlers(indexer).index_document(INDEX_ARGS, attempt=1)

    assert indexer.finals == [False]  # ran once, returned normally: no RetryTask, no raise


@pytest.mark.parametrize("status", [401, 403, 404])
async def test_index_deployment_fault_fails_loudly_without_retry(status: int) -> None:
    error = ModelRequestRejected(ModelRole.EMBEDDER, status_code=status)

    with pytest.raises(ModelRequestRejected):
        await _handlers(Indexer(error)).index_document(INDEX_ARGS, attempt=1)


async def test_fetch_transient_asks_for_a_retry() -> None:
    handlers = _handlers(fetcher=Fetcher(FetchTransient(FetchReason.TIMEOUT)))

    with pytest.raises(RetryTask):
        await handlers.fetch_file(FETCH_ARGS, attempt=1)


@pytest.mark.parametrize(("attempt", "defer_s"), [(1, 4.0), (2, 8.0), (3, 10.0)])
async def test_retry_delay_backs_off_with_the_attempt_number(attempt: int, defer_s: float) -> None:
    index = _handlers(Indexer(ModelUnavailable(ModelRole.EMBEDDER, attempts=3)))
    fetch = _handlers(fetcher=Fetcher(FetchTransient(FetchReason.TIMEOUT)))

    with pytest.raises(RetryTask) as from_index:
        await index.index_document(INDEX_ARGS, attempt=attempt)
    with pytest.raises(RetryTask) as from_fetch:
        await fetch.fetch_file(FETCH_ARGS, attempt=attempt)

    assert (from_index.value.defer_s, from_fetch.value.defer_s) == (defer_s, defer_s)


async def test_fetch_namespace_purging_is_terminal() -> None:
    await _handlers(fetcher=Fetcher(NamespacePurging())).fetch_file(FETCH_ARGS, attempt=1)


async def test_fetch_passes_final_attempt_flag() -> None:
    fetcher = Fetcher()

    await _handlers(fetcher=fetcher).fetch_file(FETCH_ARGS, attempt=MAX_ATTEMPTS)

    assert fetcher.finals == [True]


async def test_delete_stored_files_forwards_ids() -> None:
    cleaner = Cleaner()
    deletion = uuid.uuid4()

    await _handlers(cleaner=cleaner).delete_stored_files(
        {"namespace_id": str(NS), "storage_deletion_id": str(deletion)}
    )

    assert cleaner.calls == [(NS, deletion)]


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"namespace_id": "nope", "document_id": str(DOC), "expected_hash": "h"},
        {"namespace_id": str(NS), "document_id": str(DOC)},
    ],
)
async def test_bad_index_arguments_are_rejected(args: dict[str, Any]) -> None:
    with pytest.raises(InvalidTaskArguments):
        await _handlers().index_document(args, attempt=1)


async def test_deliver_webhook_forwards_ids() -> None:
    webhooks = Webhooks()
    delivery = uuid.uuid4()

    await _handlers(webhooks=webhooks).deliver_webhook(
        {"namespace_id": str(NS), "delivery_id": str(delivery)}
    )

    assert webhooks.calls == [(NS, delivery)]


async def test_deliver_webhook_rejects_bad_arguments() -> None:
    with pytest.raises(InvalidTaskArguments):
        await _handlers().deliver_webhook({"namespace_id": str(NS), "delivery_id": "nope"})


APP = uuid.uuid4()
PURGE_ARGS = {"client_app_id": str(APP), "namespace_id": str(NS)}


async def test_purge_passes_both_ids_to_the_service() -> None:
    purger = Purger()

    await _handlers(purger=purger).purge_namespace(PURGE_ARGS)

    assert purger.calls == [(APP, NS)]


async def test_purge_deferral_becomes_a_retry_with_the_same_delay() -> None:
    handlers = _handlers(purger=Purger(PurgeDeferred(4.5)))

    with pytest.raises(RetryTask) as retry:
        await handlers.purge_namespace(PURGE_ARGS)

    assert retry.value.defer_s == 4.5


@pytest.mark.parametrize("missing", ["client_app_id", "namespace_id"])
async def test_purge_rejects_missing_or_malformed_ids(missing: str) -> None:
    args = {k: v for k, v in PURGE_ARGS.items() if k != missing}

    with pytest.raises(InvalidTaskArguments):
        await _handlers().purge_namespace(args)
    with pytest.raises(InvalidTaskArguments):
        await _handlers().purge_namespace({**args, missing: "not-a-uuid"})
