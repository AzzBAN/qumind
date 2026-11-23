"""Worker settings and task translation (no Redis, no database)."""

import uuid
from typing import Any

import pytest
from arq import Retry
from arq.worker import Function
from pydantic import SecretStr

from qumind.core.config import (
    ModelRole,
    ModelRoleSettings,
    PurgeSettings,
    Settings,
    SweepSettings,
)
from qumind.core.db.session import Database
from qumind.core.errors import ConfigurationError
from qumind.core.jobs.arq_queue import json_deserializer, json_serializer
from qumind.core.jobs.errors import PipelineRoleNotConfigured
from qumind.core.jobs.queue import InMemoryTaskQueue
from qumind.core.jobs.registry import PipelineRegistry
from qumind.core.jobs.runner import JobRunner
from qumind.core.jobs.tasks import RetryTask
from qumind.core.runtime import build_runtime
from qumind.worker import tasks
from qumind.worker.main import build_worker_settings, sweep_schedule, task_functions
from tests.unit.api.conftest import make_settings

TASK_NAMES = {
    "index_document",
    "fetch_file",
    "delete_stored_files",
    "run_job",
    "deliver_webhook",
    "purge_namespace",
}
MAX_TRIES = 3
ATTEMPT = 2
DEFER_S = 9.0


def test_every_task_keeps_no_result_so_a_job_id_is_free_after_its_run() -> None:
    functions: list[Function] = task_functions(MAX_TRIES)

    assert {f.name for f in functions} == TASK_NAMES
    assert {f.keep_result_s for f in functions} == {0}
    assert {f.max_tries for f in functions if f.name != "purge_namespace"} == {MAX_TRIES}


def test_purge_task_has_its_own_generous_tries_and_timeout() -> None:
    purge = PurgeSettings(max_tries=777, task_timeout_s=4321.0)

    (function,) = [f for f in task_functions(MAX_TRIES, purge) if f.name == "purge_namespace"]

    assert (function.max_tries, function.timeout_s) == (777, 4321.0)


@pytest.mark.parametrize(
    ("interval_s", "minutes", "seconds"),
    [
        (30, None, {0, 30}),
        (10, None, {0, 10, 20, 30, 40, 50}),
        (0.2, None, set(range(60))),
        (60, set(range(60)), {0}),
        (300, {0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55}, {0}),
        (86_400, {0}, {0}),
    ],
)
def test_sweep_schedule(interval_s: float, minutes: set[int] | None, seconds: set[int]) -> None:
    fields = sweep_schedule(interval_s)

    assert (fields.minute, fields.second) == (minutes, seconds)


def test_worker_settings_use_json_wire_format_and_config_limits() -> None:
    settings = make_settings()

    built: dict[str, Any] = build_worker_settings(settings)

    assert built["job_serializer"] is json_serializer
    assert built["job_deserializer"] is json_deserializer
    assert built["max_tries"] == settings.task_max_attempts
    assert built["max_jobs"] == settings.worker_max_jobs
    assert built["keep_result"] == 0
    assert [job.name for job in built["cron_jobs"]] == ["sweep"]


def test_arq_job_timeout_outlasts_the_runner_timeout_by_the_lease_grace() -> None:
    settings = make_settings()

    built: dict[str, Any] = build_worker_settings(settings)

    # The runner's own asyncio.timeout (job_timeout_s) must fire first and record job_timeout.
    assert built["job_timeout"] == settings.job_timeout_s + settings.sweep.job_lease_grace_s
    assert built["job_timeout"] > settings.job_timeout_s
    assert built["job_completion_wait"] >= int(built["job_timeout"])


def test_sweep_cron_keeps_its_result_for_about_one_interval_so_it_stays_unique() -> None:
    settings = make_settings()

    built: dict[str, Any] = build_worker_settings(settings)

    (sweep,) = built["cron_jobs"]
    assert sweep.keep_result_s == settings.sweep.interval_s


class _Handlers:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.attempts: list[int] = []

    async def index_document(self, args: dict[str, str], *, attempt: int) -> None:
        self.attempts.append(attempt)
        if self.error is not None:
            raise self.error

    async def run_job(self, args: dict[str, str]) -> None:
        if self.error is not None:
            raise self.error

    async def purge_namespace(self, args: dict[str, str]) -> None:
        if self.error is not None:
            raise self.error
        self.purged = [*getattr(self, "purged", []), dict(args)]

    async def deliver_webhook(self, args: dict[str, str]) -> None:
        self.delivered = [*getattr(self, "delivered", []), dict(args)]


def _ctx(handlers: _Handlers) -> dict[str, Any]:
    return {"handlers": handlers, "job_try": ATTEMPT}


async def test_task_passes_arq_job_try_as_the_attempt() -> None:
    handlers = _Handlers()

    await tasks.index_document(_ctx(handlers), {"namespace_id": str(uuid.uuid4())})

    assert handlers.attempts == [ATTEMPT]


async def test_retry_request_becomes_arq_retry_with_the_deferral() -> None:
    with pytest.raises(Retry) as retry:
        await tasks.run_job(_ctx(_Handlers(RetryTask(DEFER_S))), {})

    assert retry.value.defer_score == int(DEFER_S * 1000)


async def test_other_errors_propagate_unchanged() -> None:
    with pytest.raises(ValueError, match="boom"):
        await tasks.index_document(_ctx(_Handlers(ValueError("boom"))), {})


async def test_deliver_webhook_task_forwards_its_arguments_to_the_handlers() -> None:
    handlers = _Handlers()

    await tasks.deliver_webhook(_ctx(handlers), {"delivery_id": "x"})

    assert handlers.delivered == [{"delivery_id": "x"}]  # type: ignore[attr-defined]


async def test_purge_task_forwards_its_arguments_and_turns_a_retry_into_arq_retry() -> None:
    handlers = _Handlers()
    await tasks.purge_namespace(_ctx(handlers), {"namespace_id": "x"})
    assert handlers.purged == [{"namespace_id": "x"}]  # type: ignore[attr-defined]

    with pytest.raises(Retry) as retry:
        await tasks.purge_namespace(_ctx(_Handlers(RetryTask(DEFER_S))), {})

    assert retry.value.defer_score == int(DEFER_S * 1000)


def _runtime_settings(*, with_admin_url: bool = True) -> Settings:
    models = {
        role: ModelRoleSettings(base_url="http://localhost:1/v1", model=f"m-{role}")
        for role in ModelRole
    }
    admin = SecretStr("postgresql+asyncpg://admin:x@localhost/q") if with_admin_url else None
    return make_settings().model_copy(update={"models": models, "admin_database_url": admin})


async def test_runtime_does_not_expose_the_privileged_database() -> None:
    runtime, _ = build_runtime(_runtime_settings(), InMemoryTaskQueue(), PipelineRegistry())

    try:
        held = [getattr(runtime, name) for name in type(runtime).__slots__]
        assert [v for v in held if isinstance(v, Database)] == [runtime.database]
        assert not hasattr(runtime, "admin_database")
    finally:
        await runtime.aclose()


def test_worker_startup_fails_fast_without_an_admin_database_url() -> None:
    with pytest.raises(ConfigurationError, match="QUMIND_ADMIN_DATABASE_URL"):
        build_runtime(_runtime_settings(with_admin_url=False), InMemoryTaskQueue())


@pytest.mark.parametrize(
    ("missing_role", "expected_pipelines"),
    [
        (ModelRole.GENERATOR, {"grounded_generation"}),
        (ModelRole.VERIFIER, {"grounded_generation", "grounding_check"}),
    ],
)
def test_worker_refuses_start_when_pipeline_role_missing(
    missing_role: ModelRole, expected_pipelines: set[str]
) -> None:
    base = _runtime_settings()
    models = {r: cfg for r, cfg in base.models.items() if r is not missing_role}
    settings = base.model_copy(update={"models": models})

    with pytest.raises(PipelineRoleNotConfigured) as raised:
        build_runtime(settings, InMemoryTaskQueue())

    err = raised.value
    assert isinstance(err, ConfigurationError)
    assert err.role is missing_role
    assert err.pipeline in expected_pipelines
    assert err.data == {"pipeline": err.pipeline, "role": missing_role.value}
    assert err.pipeline in err.message
    assert missing_role.value in err.message


async def test_build_runtime_wires_lease_grace_s_into_job_runner() -> None:
    custom_grace_s = 123.0
    settings = _runtime_settings().model_copy(
        update={"sweep": SweepSettings(job_lease_grace_s=custom_grace_s)}
    )
    runtime, _ = build_runtime(settings, InMemoryTaskQueue(), PipelineRegistry())

    try:
        runner = runtime.handlers._jobs
        assert isinstance(runner, JobRunner)
        assert runner._lease_grace_s == custom_grace_s
    finally:
        await runtime.aclose()
