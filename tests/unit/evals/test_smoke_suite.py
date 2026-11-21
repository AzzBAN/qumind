"""The smoke suite's chunking part, per chunker and language (no database, no models).

The retrieval part needs Postgres; it is covered in ``tests/integration/evals``.
"""

from evals.chunking import CHUNKING_METRICS
from evals.corpus import DEFAULT_DATA_DIR, REQUIRED_LANGUAGES
from evals.grounding import GROUNDING_METRICS
from evals.retrieval_specs import RETRIEVAL_METRICS
from evals.schema import EvalReport
from evals.suite import Suite, SuiteContext, run_suite
from evals.suites import SUITES
from evals.suites.smoke import run_chunking

CHUNKING_PART = Suite(
    name="smoke-chunking", description="Chunking part.", metrics=CHUNKING_METRICS, run=run_chunking
)


async def _chunking_report() -> EvalReport:
    return await run_suite(CHUNKING_PART, SuiteContext(models="fake", data_dir=DEFAULT_DATA_DIR))


def test_smoke_and_full_declare_chunking_retrieval_and_grounding_metrics() -> None:
    expected = {spec.name for spec in CHUNKING_METRICS + RETRIEVAL_METRICS + GROUNDING_METRICS}
    for name in ("smoke", "full"):
        declared = {spec.name for spec in SUITES[name].metrics}
        assert expected == declared


async def test_smoke_reports_every_chunking_metric_for_every_language() -> None:
    report = await _chunking_report()

    measured = {(m.metric, m.labels["language"]) for m in report.measurements}
    expected = {(spec.name, lang) for spec in CHUNKING_METRICS for lang in REQUIRED_LANGUAGES}
    assert expected <= measured


async def test_smoke_labels_each_measurement_with_its_chunker() -> None:
    report = await _chunking_report()

    assert all("chunker" in m.labels for m in report.measurements)
    assert "fixed_window_reference" in {m.labels["chunker"] for m in report.measurements}


async def test_reference_chunker_loses_no_source_text() -> None:
    report = await _chunking_report()

    coverage = [m.value for m in report.measurements if m.metric == "chunking.source_coverage"]
    assert coverage
    assert all(value == 1.0 for value in coverage)


async def test_structure_aware_chunker_beats_the_reference_on_boundaries() -> None:
    report = await _chunking_report()
    values = {
        (m.metric.removeprefix("chunking."), m.labels["chunker"], m.labels["language"]): m.value
        for m in report.measurements
    }

    for language in REQUIRED_LANGUAGES:
        for metric in ("top_level_boundary_respect", "section_boundary_respect"):
            ours = values[(metric, "structure_aware", language)]
            assert ours > values[(metric, "fixed_window_reference", language)]
        assert values[("top_level_boundary_respect", "structure_aware", language)] == 1.0
        assert values[("source_coverage", "structure_aware", language)] == 1.0
        assert values[("over_max_rate", "structure_aware", language)] == 0.0
        assert values[("undersized_split_rate", "structure_aware", language)] == 0.0
