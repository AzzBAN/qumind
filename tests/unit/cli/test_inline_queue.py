from collections.abc import Mapping

import pytest

from qumind.cli.inline_queue import InlineQueue
from qumind.core.jobs.tasks import RetryTask


class _Handlers:
    def __init__(self, *, retries: int = 0, fail: bool = False) -> None:
        self.indexed: list[tuple[Mapping[str, str], int]] = []
        self.jobs: list[Mapping[str, str]] = []
        self._retries = retries
        self._fail = fail

    async def index_document(self, args: Mapping[str, str], *, attempt: int) -> None:
        if self._fail:
            raise ValueError("boom")
        if attempt <= self._retries:
            raise RetryTask(0.0)
        self.indexed.append((args, attempt))

    async def fetch_file(self, args: Mapping[str, str], *, attempt: int) -> None:
        raise AssertionError

    async def delete_stored_files(self, args: Mapping[str, str]) -> None:
        raise AssertionError

    async def run_job(self, args: Mapping[str, str]) -> None:
        self.jobs.append(args)


async def test_drain_runs_queued_tasks_in_order_with_their_arguments() -> None:
    queue = InlineQueue(max_attempts=3)
    handlers = _Handlers()
    await queue.enqueue("index_document", {"d": "1"})
    await queue.enqueue("run_job", {"j": "1"})

    report = await queue.drain(handlers)

    assert report.ran == 2
    assert handlers.indexed == [({"d": "1"}, 1)]
    assert handlers.jobs == [{"j": "1"}]


async def test_enqueue_of_a_queued_job_id_is_not_accepted_until_it_has_run() -> None:
    queue = InlineQueue(max_attempts=3)

    first = await queue.enqueue("index_document", {}, job_id="x")
    again = await queue.enqueue("index_document", {}, job_id="x")
    await queue.drain(_Handlers())
    after = await queue.enqueue("index_document", {}, job_id="x")

    assert (first, again, after) == (True, False, True)


async def test_retry_reruns_the_task_with_the_next_attempt_number() -> None:
    queue = InlineQueue(max_attempts=3)
    handlers = _Handlers(retries=2)
    await queue.enqueue("index_document", {"d": "1"})

    report = await queue.drain(handlers)

    assert report.ran == 1
    assert handlers.indexed == [({"d": "1"}, 3)]


async def test_task_still_retrying_after_max_attempts_is_reported_failed() -> None:
    queue = InlineQueue(max_attempts=2)
    await queue.enqueue("index_document", {})

    report = await queue.drain(_Handlers(retries=5))

    assert report.failed == ("index_document",)


async def test_a_failing_task_does_not_stop_later_tasks() -> None:
    queue = InlineQueue(max_attempts=2)
    handlers = _Handlers(fail=True)
    await queue.enqueue("index_document", {})
    await queue.enqueue("run_job", {"j": "1"})

    report = await queue.drain(handlers)

    assert report.failed == ("index_document",)
    assert handlers.jobs == [{"j": "1"}]


async def test_webhook_and_purge_tasks_are_skipped() -> None:
    queue = InlineQueue(max_attempts=2)
    await queue.enqueue("deliver_webhook", {})
    await queue.enqueue("purge_namespace", {})

    report = await queue.drain(_Handlers())

    assert report.skipped == ("deliver_webhook", "purge_namespace")
    assert report.ran == 0


def test_max_attempts_must_be_positive() -> None:
    with pytest.raises(ValueError, match="max_attempts"):
        InlineQueue(max_attempts=0)
