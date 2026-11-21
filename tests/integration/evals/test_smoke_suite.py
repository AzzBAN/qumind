"""The smoke suite end to end: real Postgres + pgvector, the worker's handlers, fake models."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest

from evals.corpus import DEFAULT_DATA_DIR, REQUIRED_LANGUAGES
from evals.database import DatabaseProvider, EvalDatabaseUrls
from evals.grounding import GROUNDING_METRICS
from evals.retrieval_specs import RETRIEVAL_METRICS
from evals.run import default_baseline_path
from evals.schema import EvalReport
from evals.suite import SuiteContext, run_suite
from evals.suites.smoke import SMOKE
from evals.thresholds import check_thresholds, default_thresholds_path, load_thresholds
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration

LATENCY = "latency_ms"  # wall-clock metrics vary by machine and load


def _provider(urls: DbUrls) -> DatabaseProvider:
    @asynccontextmanager
    async def provide() -> AsyncIterator[EvalDatabaseUrls]:
        yield EvalDatabaseUrls(app=urls.app, owner=urls.owner)

    return provide


async def _smoke(urls: DbUrls) -> EvalReport:
    context = SuiteContext(models="fake", data_dir=DEFAULT_DATA_DIR, database=_provider(urls))
    return await run_suite(SMOKE, context)


def _gated_values(report: EvalReport) -> dict[str, float]:
    return {m.key: m.value for m in report.measurements if LATENCY not in m.metric}


async def test_smoke_suite_meets_committed_baseline_and_thresholds(migrated_db: DbUrls) -> None:
    report = await _smoke(migrated_db)

    baseline = EvalReport.model_validate_json(default_baseline_path("smoke", "fake").read_bytes())
    thresholds = load_thresholds(default_thresholds_path("smoke", "fake"))
    assert check_thresholds(thresholds, report.measurements) == []
    assert _gated_values(report) == _gated_values(baseline)


async def test_smoke_suite_measures_every_retrieval_and_grounding_metric_in_every_language(
    migrated_db: DbUrls,
) -> None:
    report = await _smoke(migrated_db)

    measured = {(m.metric, m.labels["language"]) for m in report.measurements}
    for spec in (*RETRIEVAL_METRICS, *GROUNDING_METRICS):
        for language in REQUIRED_LANGUAGES:
            assert (spec.name, language) in measured


async def test_smoke_suite_is_deterministic_with_fake_models(migrated_db: DbUrls) -> None:
    first = await _smoke(migrated_db)

    second = await _smoke(migrated_db)

    assert _gated_values(first) == _gated_values(second)
