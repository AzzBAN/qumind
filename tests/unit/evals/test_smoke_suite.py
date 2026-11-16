"""The smoke suite measures every chunking metric per chunker and per language."""

from evals.chunking import CHUNKING_METRICS
from evals.corpus import DEFAULT_DATA_DIR, REQUIRED_LANGUAGES
from evals.suite import SuiteContext, run_suite
from evals.suites import SUITES


async def test_smoke_reports_every_chunking_metric_for_every_language() -> None:
    report = await run_suite(
        SUITES["smoke"], SuiteContext(models="fake", data_dir=DEFAULT_DATA_DIR)
    )

    measured = {(m.metric, m.labels["language"]) for m in report.measurements}
    expected = {(spec.name, lang) for spec in CHUNKING_METRICS for lang in REQUIRED_LANGUAGES}
    assert expected <= measured


async def test_smoke_labels_each_measurement_with_its_chunker() -> None:
    report = await run_suite(
        SUITES["smoke"], SuiteContext(models="fake", data_dir=DEFAULT_DATA_DIR)
    )

    assert all("chunker" in m.labels for m in report.measurements)
    assert "fixed_window_reference" in {m.labels["chunker"] for m in report.measurements}


async def test_reference_chunker_loses_no_source_text() -> None:
    report = await run_suite(
        SUITES["smoke"], SuiteContext(models="fake", data_dir=DEFAULT_DATA_DIR)
    )

    coverage = [m.value for m in report.measurements if m.metric == "chunking.source_coverage"]
    assert coverage
    assert all(value == 1.0 for value in coverage)
