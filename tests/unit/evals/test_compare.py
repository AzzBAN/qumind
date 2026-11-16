"""Baseline comparison: gated metrics fail only beyond tolerance in the bad direction."""

from datetime import UTC, datetime

import pytest

from evals.compare import Verdict, compare_reports, render_summary
from evals.schema import Direction, EvalReport, Measurement, MetricSpec, RunInfo

HIGHER = MetricSpec(
    name="toy.recall",
    description="Higher is better.",
    unit="ratio",
    direction=Direction.HIGHER_IS_BETTER,
    tolerance=0.05,
)
LOWER = MetricSpec(
    name="toy.duplicates",
    description="Lower is better.",
    unit="ratio",
    direction=Direction.LOWER_IS_BETTER,
    tolerance=0.0,
)
INFO = MetricSpec(
    name="toy.latency_ms",
    description="Reported, never gated.",
    unit="ms",
    direction=Direction.INFORMATIONAL,
    tolerance=0.0,
)
LABELS = {"language": "id"}


def _report(
    *measurements: Measurement, specs: tuple[MetricSpec, ...] = (HIGHER, LOWER, INFO)
) -> EvalReport:
    return EvalReport(
        run=RunInfo(
            suite="toy",
            models="fake",
            started_at=datetime(2026, 11, 16, tzinfo=UTC),
            duration_ms=1,
        ),
        metrics=specs,
        measurements=measurements,
    )


def _m(spec: MetricSpec, value: float) -> Measurement:
    return Measurement(metric=spec.name, labels=LABELS, value=value)


@pytest.mark.parametrize(
    ("spec", "before", "after", "verdict"),
    [
        (HIGHER, 0.90, 0.95, Verdict.IMPROVED),
        (HIGHER, 0.90, 0.90, Verdict.UNCHANGED),
        (HIGHER, 0.90, 0.86, Verdict.WITHIN_TOLERANCE),
        (HIGHER, 0.90, 0.80, Verdict.REGRESSED),
        (LOWER, 0.10, 0.05, Verdict.IMPROVED),
        (LOWER, 0.10, 0.11, Verdict.REGRESSED),
        (INFO, 10.0, 99.0, Verdict.INFORMATIONAL),
    ],
)
def test_verdict_depends_on_direction_and_tolerance(
    spec: MetricSpec, before: float, after: float, verdict: Verdict
) -> None:
    comparison = compare_reports(_report(_m(spec, before)), _report(_m(spec, after)))

    assert [delta.verdict for delta in comparison.deltas] == [verdict]
    assert comparison.has_regressions is (verdict is Verdict.REGRESSED)


def test_gated_metric_missing_from_current_run_is_a_regression() -> None:
    comparison = compare_reports(_report(_m(HIGHER, 0.9)), _report())

    assert [delta.verdict for delta in comparison.deltas] == [Verdict.MISSING]
    assert comparison.has_regressions


def test_missing_informational_metric_is_not_a_regression() -> None:
    comparison = compare_reports(_report(_m(INFO, 1.0)), _report())

    assert not comparison.has_regressions


def test_metric_new_in_current_run_is_reported_but_passes() -> None:
    comparison = compare_reports(_report(), _report(_m(HIGHER, 0.5)))

    assert [delta.verdict for delta in comparison.deltas] == [Verdict.NEW]
    assert not comparison.has_regressions


def test_measurements_with_different_labels_are_compared_separately() -> None:
    english = Measurement(metric=HIGHER.name, labels={"language": "en"}, value=0.9)
    indonesian = Measurement(metric=HIGHER.name, labels={"language": "id"}, value=0.9)
    worse_indonesian = indonesian.model_copy(update={"value": 0.1})

    comparison = compare_reports(_report(english, indonesian), _report(english, worse_indonesian))

    verdicts = {delta.labels["language"]: delta.verdict for delta in comparison.deltas}
    assert verdicts == {"en": Verdict.UNCHANGED, "id": Verdict.REGRESSED}


def test_summary_shows_before_after_and_overall_result() -> None:
    comparison = compare_reports(_report(_m(HIGHER, 0.9)), _report(_m(HIGHER, 0.8)))

    summary = render_summary(_report(_m(HIGHER, 0.8)), comparison)

    assert "toy.recall{language=id}" in summary
    assert "0.9000" in summary
    assert "0.8000" in summary
    assert "regressed" in summary
    assert "FAIL" in summary


def test_summary_without_baseline_lists_values_and_passes() -> None:
    summary = render_summary(_report(_m(HIGHER, 0.8)), None)

    assert "0.8000" in summary
    assert "no baseline" in summary
    assert "PASS" in summary
