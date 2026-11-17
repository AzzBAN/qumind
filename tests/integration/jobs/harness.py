"""Run the real arq worker in burst mode against the test Redis, with handlers under test."""

import uuid
from collections.abc import Mapping
from typing import Any

from arq.worker import Worker

from qumind.core.jobs.arq_queue import (
    json_deserializer,
    json_serializer,
    redis_settings_from_url,
)
from qumind.core.jobs.handlers import TaskHandlers
from qumind.worker.main import task_functions

MAX_ATTEMPTS = 3
POLL_DELAY_S = 0.05
HEALTH_CHECK_S = 3600


class Unused:
    """A collaborator the test never reaches; any call is a test bug."""

    def __getattr__(self, name: str) -> Any:
        msg = f"unexpected call to {name}"
        raise AssertionError(msg)


async def run_burst(
    redis_url: str, handlers: TaskHandlers, *, max_tries: int = MAX_ATTEMPTS
) -> Worker:
    """Process everything queued (including immediate retries), then stop."""
    worker = Worker(
        functions=task_functions(max_tries),
        redis_settings=redis_settings_from_url(redis_url),
        ctx={"handlers": handlers},
        burst=True,
        poll_delay=POLL_DELAY_S,
        max_tries=max_tries,
        keep_result=0,
        job_serializer=json_serializer,
        job_deserializer=json_deserializer,
        handle_signals=False,
        health_check_interval=HEALTH_CHECK_S,
    )
    try:
        await worker.async_run()
    finally:
        await worker.close()
    return worker


def job_args(namespace_id: uuid.UUID, job_id: uuid.UUID) -> Mapping[str, str]:
    return {"namespace_id": str(namespace_id), "job_id": str(job_id)}
