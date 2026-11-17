"""arq task functions: thin translations from the queue's call to ``TaskHandlers``.

Each function reads the handlers from the worker context, passes the message (strings only,
always with ``namespace_id``) and arq's 1-based ``job_try``, and turns a core ``RetryTask``
into arq's ``Retry``. No business rule lives here.

"""

from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from arq import Retry

from qumind.core.jobs.handlers import TaskHandlers
from qumind.core.jobs.tasks import RetryTask

__all__ = [
    "delete_stored_files",
    "deliver_webhook",
    "fetch_file",
    "index_document",
    "purge_namespace",
    "run_job",
    "sweep",
]

type WorkerContext = dict[str, Any]


def _handlers(ctx: WorkerContext) -> TaskHandlers:
    handlers: TaskHandlers = ctx["handlers"]
    return handlers


async def _retrying(call: Callable[[], Awaitable[None]]) -> None:
    try:
        await call()
    except RetryTask as retry:
        raise Retry(defer=retry.defer_s) from retry


async def index_document(ctx: WorkerContext, args: Mapping[str, str]) -> None:
    await _retrying(lambda: _handlers(ctx).index_document(args, attempt=ctx["job_try"]))


async def fetch_file(ctx: WorkerContext, args: Mapping[str, str]) -> None:
    await _retrying(lambda: _handlers(ctx).fetch_file(args, attempt=ctx["job_try"]))


async def delete_stored_files(ctx: WorkerContext, args: Mapping[str, str]) -> None:
    await _handlers(ctx).delete_stored_files(args)


async def run_job(ctx: WorkerContext, args: Mapping[str, str]) -> None:
    await _retrying(lambda: _handlers(ctx).run_job(args))


async def sweep(ctx: WorkerContext) -> None:
    depth = ctx.get("queue_depth")
    if depth is not None:
        await depth.report()
    await _handlers(ctx).sweep()


async def deliver_webhook(ctx: WorkerContext, args: Mapping[str, str]) -> None:
    await _handlers(ctx).deliver_webhook(args)


async def purge_namespace(ctx: WorkerContext, args: Mapping[str, str]) -> None:
    await _retrying(lambda: _handlers(ctx).purge_namespace(args))
