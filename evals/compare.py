"""Before/after comparison of two reports, and the human-readable summary."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from evals.schema import Direction, EvalReport, Measurement, MetricSpec

_EPSILON = 1e-9


class Verdict(StrEnum):
    IMPROVED = "improved"
    UNCHANGED = "unchanged"
    WITHIN_TOLERANCE = "within_tolerance"
    REGRESSED = "regressed"
    NEW = "new"
    MISSING = "missing"
    INFORMATIONAL = "informational"


_FAILING = frozenset({Verdict.REGRESSED, Verdict.MISSING})


@dataclass(frozen=True, slots=True)
class MetricDelta:
    key: str
    labels: Mapping[str, str]
    before: float | None
    after: float | None
    verdict: Verdict


@dataclass(frozen=True, slots=True)
class Comparison:
    deltas: tuple[MetricDelta, ...]

    @property
    def regressions(self) -> tuple[MetricDelta, ...]:
        return tuple(delta for delta in self.deltas if delta.verdict in _FAILING)

    @property
    def has_regressions(self) -> bool:
        return bool(self.regressions)


def _verdict(spec: MetricSpec, before: float, after: float) -> Verdict:
    if spec.direction is Direction.INFORMATIONAL:
        return Verdict.INFORMATIONAL
    gain = after - before if spec.direction is Direction.HIGHER_IS_BETTER else before - after
    if gain > _EPSILON:
        return Verdict.IMPROVED
    if gain >= -_EPSILON:
        return Verdict.UNCHANGED
    if gain >= -(spec.tolerance + _EPSILON):
        return Verdict.WITHIN_TOLERANCE
    return Verdict.REGRESSED


def _delta(
    present: Measurement,
    before: Measurement | None,
    after: Measurement | None,
    spec: MetricSpec | None,
) -> MetricDelta:
    is_gated = spec is not None and spec.direction is not Direction.INFORMATIONAL
    if after is None:
        verdict = Verdict.MISSING if is_gated else Verdict.INFORMATIONAL
    elif before is None:
        verdict = Verdict.NEW
    elif spec is None:
        verdict = Verdict.INFORMATIONAL
    else:
        verdict = _verdict(spec, before.value, after.value)
    return MetricDelta(
        key=present.key,
        labels=present.labels,
        before=before.value if before else None,
        after=after.value if after else None,
        verdict=verdict,
    )


def compare_reports(baseline: EvalReport, current: EvalReport) -> Comparison:
    """Gate with the current run's specs (code is the source of truth), else the baseline's."""
    before = {m.key: m for m in baseline.measurements}
    after = {m.key: m for m in current.measurements}
    deltas = []
    for key in sorted(before.keys() | after.keys()):
        present = after.get(key) or before[key]
        spec = current.spec(present.metric) or baseline.spec(present.metric)
        deltas.append(_delta(present, before.get(key), after.get(key), spec))
    return Comparison(deltas=tuple(deltas))


def _number(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def _signed(delta: MetricDelta) -> str:
    if delta.before is None or delta.after is None:
        return "-"
    return f"{delta.after - delta.before:+.4f}"


def _comparison_rows(comparison: Comparison) -> list[tuple[str, ...]]:
    header = ("metric", "before", "after", "delta", "verdict")
    rows = [
        (d.key, _number(d.before), _number(d.after), _signed(d), d.verdict.value)
        for d in comparison.deltas
    ]
    return [header, *rows]


def _row(row: Sequence[str], widths: Sequence[int]) -> str:
    cells = [row[0].ljust(widths[0])]
    cells.extend(cell.rjust(width) for cell, width in zip(row[1:], widths[1:], strict=True))
    return "  ".join(cells).rstrip()


def _table(rows: Sequence[Sequence[str]]) -> list[str]:
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return [_row(row, widths) for row in rows]


def render_summary(report: EvalReport, comparison: Comparison | None) -> str:
    run = report.run
    lines = [
        f"Eval suite {run.suite!r} (models={run.models}, schema v{report.schema_version}): "
        f"{len(report.measurements)} measurements in {run.duration_ms} ms",
    ]
    if comparison is None:
        lines.append("Baseline: no baseline found, comparison skipped.")
        rows = [("metric", "value")] + [(m.key, _number(m.value)) for m in report.measurements]
        lines.extend(["", *_table(rows), "", "Result: PASS (nothing to compare)"])
        return "\n".join(lines)
    lines.extend(["", *_table(_comparison_rows(comparison)), ""])
    regressions = comparison.regressions
    if regressions:
        lines.append(f"Result: FAIL ({len(regressions)} regressed or missing)")
        lines.extend(f"  - {d.key}: {d.verdict.value}" for d in regressions)
    else:
        lines.append("Result: PASS (no regressions beyond tolerance)")
    return "\n".join(lines)
