"""Queue tasks of the jobs module: names, deterministic queue IDs, arguments (D28, B16).

Messages carry only strings, and always ``namespace_id``. The index, fetch, and file-deletion
task names live beside their producers in ``ingestion.tasks`` and ``documents.tasks``.
"""

import random
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from qumind.core.ingestion.tasks import TaskEnqueuer, enqueue_after_commit

RUN_JOB_TASK = "run_job"
DELIVER_WEBHOOK_TASK = "deliver_webhook"
SWEEP_TASK = "sweep"


class RetryTask(Exception):  # noqa: N818  # control-flow signal, not an error condition
    """Raised by a task handler to ask the queue to run it again after ``defer_s``."""

    def __init__(self, defer_s: float) -> None:
        super().__init__(f"retry in {defer_s}s")
        self.defer_s = defer_s


DEFAULT_JITTER_FRACTION = 0.25
_MAX_DOUBLINGS = 64  # 2**64 already dwarfs any cap; bounds the exponent for a huge attempt number


def _proportional_jitter(delay_s: float) -> float:
    jitter: float = random.uniform(0.0, delay_s * DEFAULT_JITTER_FRACTION)  # noqa: S311
    return jitter


@dataclass(frozen=True, slots=True)
class RetryDelays:
    """Exponential backoff with jitter for a retried task (``attempt`` is 1-based).

    The delay before retrying after attempt ``n`` is ``base_s * 2 ** (n - 1)`` plus
    ``jitter(that delay)`` seconds, never more than ``max_s``. ``jitter`` is injectable so
    tests are deterministic; the default adds up to a quarter of the delay.
    """

    base_s: float
    max_s: float
    jitter: Callable[[float], float] = _proportional_jitter

    def for_attempt(self, attempt: int) -> float:
        if attempt < 1:
            msg = f"attempt numbers start at 1, got {attempt}"
            raise ValueError(msg)
        exponential = self.base_s * 2.0 ** min(attempt - 1, _MAX_DOUBLINGS)
        capped = min(exponential, self.max_s)
        return min(capped + self.jitter(capped), self.max_s)


def run_job_queue_id(job_id: uuid.UUID) -> str:
    return f"job:{job_id}"


def run_job_args(namespace_id: uuid.UUID, job_id: uuid.UUID) -> Mapping[str, str]:
    return {"namespace_id": str(namespace_id), "job_id": str(job_id)}


def webhook_queue_id(delivery_id: uuid.UUID) -> str:
    return f"webhook:{delivery_id}"


def webhook_args(namespace_id: uuid.UUID, delivery_id: uuid.UUID) -> Mapping[str, str]:
    return {"namespace_id": str(namespace_id), "delivery_id": str(delivery_id)}


async def enqueue_run_job(queue: TaskEnqueuer, namespace_id: uuid.UUID, job_id: uuid.UUID) -> None:
    """Queue a committed job's run. A failed enqueue is logged; the sweeper re-enqueues it."""
    await enqueue_after_commit(
        queue,
        RUN_JOB_TASK,
        run_job_args(namespace_id, job_id),
        job_id=run_job_queue_id(job_id),
    )
