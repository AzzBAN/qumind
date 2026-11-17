"""``qumind-worker`` entry point: arq worker settings and lifecycle hooks.

``build_worker_settings`` returns the arq settings dict for a ``Settings``; ``main`` runs it.
Every task is registered with ``keep_result=0``: the database is the source of truth, and a
retained result would make arq refuse a later enqueue of the same deterministic job ID (D28).
The sweep cron is the exception: its ID is its fire time, so its result is kept for about one
interval to keep a tick unique across worker processes.
"""

import math
from dataclasses import dataclass
from typing import Any

from arq import cron, func
from arq.connections import RedisSettings
from arq.cron import CronJob
from arq.worker import run_worker

from qumind.core.config import PurgeSettings, Settings
from qumind.core.jobs.arq_queue import (
    ArqQueueDepth,
    ArqTaskQueue,
    json_deserializer,
    json_serializer,
    redis_settings_from_url,
)
from qumind.core.jobs.tasks import DELIVER_WEBHOOK_TASK, RUN_JOB_TASK
from qumind.core.llm.startup import warn_unauthenticated_model_roles
from qumind.core.observability import (
    QueueDepthReporter,
    configure_logging,
    configure_telemetry,
    get_logger,
    instrument_httpx,
    instrument_sqlalchemy,
)
from qumind.core.runtime import build_runtime, verify_embedding_setup
from qumind.core.tenancy.tasks import PURGE_NAMESPACE_TASK
from qumind.worker import tasks

__all__ = ["build_worker_settings", "main", "sweep_schedule", "task_functions"]

_log = get_logger(__name__)

SECONDS_PER_MINUTE = 60
MINUTES_PER_HOUR = 60


@dataclass(frozen=True, slots=True)
class CronFields:
    minute: set[int] | None
    second: set[int]


def sweep_schedule(interval_s: float) -> CronFields:
    """arq cron fields that fire about every ``interval_s`` (whole seconds below a minute,
    whole minutes from a minute up to an hour; arq cron has no finer rule)."""
    if interval_s < SECONDS_PER_MINUTE:
        step = max(1, int(interval_s))
        return CronFields(minute=None, second=set(range(0, SECONDS_PER_MINUTE, step)))
    step = min(max(1, int(interval_s // SECONDS_PER_MINUTE)), MINUTES_PER_HOUR)
    return CronFields(minute=set(range(0, MINUTES_PER_HOUR, step)), second={0})


def task_functions(max_tries: int, purge: PurgeSettings | None = None) -> list[Any]:
    """The registered tasks. The purge task defers instead of sleeping, so it gets its own
    generous ``max_tries`` and a timeout that outlasts the delete phase (spec D17)."""
    purge_settings = purge or PurgeSettings()

    def task(name: str, coroutine: Any, **options: Any) -> Any:  # noqa: ANN401  # arq's Function
        options.setdefault("max_tries", max_tries)
        return func(coroutine, name=name, keep_result=0, **options)

    return [
        task("index_document", tasks.index_document),
        task("fetch_file", tasks.fetch_file),
        task("delete_stored_files", tasks.delete_stored_files),
        task(RUN_JOB_TASK, tasks.run_job),
        task(DELIVER_WEBHOOK_TASK, tasks.deliver_webhook),
        task(
            PURGE_NAMESPACE_TASK,
            tasks.purge_namespace,
            max_tries=purge_settings.max_tries,
            timeout=purge_settings.task_timeout_s,
        ),
    ]


def _sweep_cron(settings: Settings) -> CronJob:
    fields = sweep_schedule(settings.sweep.interval_s)
    return cron(
        tasks.sweep,
        name="sweep",
        run_at_startup=True,
        unique=True,
        # Kept for about one interval: arq derives a cron's job ID from its fire time, and the
        # kept result is what makes a second worker's enqueue of the same tick a no-op.
        keep_result=settings.sweep.interval_s,
        minute=fields.minute,
        second=fields.second,
    )


def build_worker_settings(settings: Settings) -> dict[str, Any]:
    redis: RedisSettings = redis_settings_from_url(settings.redis_url.get_secret_value())
    arq_timeout_s = settings.job_timeout_s + settings.sweep.job_lease_grace_s

    async def on_startup(ctx: dict[str, Any]) -> None:
        configure_logging()
        tracing = configure_telemetry(
            endpoint=settings.otlp_endpoint, service_name=f"{settings.otel_service_name}-worker"
        )
        runtime, embedder = build_runtime(settings, ArqTaskQueue(ctx["redis"]))
        try:
            warn_unauthenticated_model_roles(settings)
            await verify_embedding_setup(runtime.database, embedder)
        except BaseException:
            await runtime.aclose()
            raise
        ctx["runtime"] = runtime
        if tracing:
            instrument_httpx()
            instrument_sqlalchemy(runtime.database.engine)
            ctx["queue_depth"] = QueueDepthReporter(ArqQueueDepth(ctx["redis"]))
        ctx["handlers"] = runtime.handlers
        _log.info("worker_started")

    async def on_shutdown(ctx: dict[str, Any]) -> None:
        runtime = ctx.get("runtime")
        if runtime is not None:
            await runtime.aclose()

    return {
        "functions": task_functions(settings.task_max_attempts, settings.purge),
        "cron_jobs": [_sweep_cron(settings)],
        "redis_settings": redis,
        "on_startup": on_startup,
        "on_shutdown": on_shutdown,
        "max_jobs": settings.worker_max_jobs,
        # Outlast the runner's own timeout by the lease grace, so ``asyncio.timeout`` in the
        # runner fires first and records ``job_timeout`` instead of arq cancelling the task.
        "job_timeout": arq_timeout_s,
        "max_tries": settings.task_max_attempts,
        "keep_result": 0,
        "job_serializer": json_serializer,
        "job_deserializer": json_deserializer,
        # Let a SIGTERM'd worker finish running tasks for up to one job timeout before arq
        # cancels (and re-queues) them.
        "job_completion_wait": math.ceil(arq_timeout_s),
    }


def main() -> None:
    settings = Settings()  # type: ignore[call-arg]  # values come from env
    run_worker(build_worker_settings(settings))
