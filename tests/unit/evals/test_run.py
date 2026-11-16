"""Eval runner CLI: run a suite, emit JSON, save and compare a baseline."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType

import pytest

from evals.errors import EvalError
from evals.run import main
from evals.schema import Direction, EvalReport, Measurement, MetricSpec
from evals.suite import Suite, SuiteContext, run_suite
from evals.suites import SUITES

SCORE = MetricSpec(
    name="toy.score",
    description="Synthetic score for runner tests.",
    unit="ratio",
    direction=Direction.HIGHER_IS_BETTER,
    tolerance=0.05,
)


def _suites(value: float, metric: str = SCORE.name) -> Mapping[str, Suite]:
    async def run(_context: SuiteContext) -> Sequence[Measurement]:
        return [Measurement(metric=metric, labels={"language": "id"}, value=value)]

    suite = Suite(name="toy", description="Toy suite.", metrics=(SCORE,), run=run)
    return MappingProxyType({suite.name: suite})


def _run(tmp_path: Path, value: float, *extra: str) -> int:
    baseline = tmp_path / "baseline.json"
    argv = ["--suite", "toy", "--baseline", str(baseline), *extra]
    return main(argv, suites=_suites(value))


def test_runner_passes_and_says_so_when_no_baseline_exists(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = _run(tmp_path, 0.9)

    assert exit_code == 0
    assert "no baseline" in capsys.readouterr().out


def test_runner_save_baseline_writes_a_valid_report(tmp_path: Path) -> None:
    exit_code = _run(tmp_path, 0.9, "--save-baseline")

    saved = EvalReport.model_validate_json((tmp_path / "baseline.json").read_text())
    assert exit_code == 0
    assert [(m.metric, m.value) for m in saved.measurements] == [("toy.score", 0.9)]


def test_runner_fails_when_below_baseline_tolerance(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(tmp_path, 0.9, "--save-baseline")
    capsys.readouterr()

    exit_code = _run(tmp_path, 0.8)

    assert exit_code == 1
    output = capsys.readouterr().out
    assert "regressed" in output
    assert "FAIL" in output


def test_runner_passes_within_baseline_tolerance(tmp_path: Path) -> None:
    _run(tmp_path, 0.9, "--save-baseline")

    assert _run(tmp_path, 0.86) == 0


def test_save_baseline_after_a_regression_records_new_numbers_and_exits_zero(
    tmp_path: Path,
) -> None:
    _run(tmp_path, 0.9, "--save-baseline")

    exit_code = _run(tmp_path, 0.5, "--save-baseline")

    saved = EvalReport.model_validate_json((tmp_path / "baseline.json").read_text())
    assert exit_code == 0
    assert saved.measurements[0].value == 0.5


def test_runner_writes_json_report_to_output_path(tmp_path: Path) -> None:
    output = tmp_path / "report.json"

    _run(tmp_path, 0.9, "--output", str(output))

    payload = json.loads(output.read_text())
    assert payload["schema_version"] == 1
    assert payload["run"]["suite"] == "toy"
    assert payload["run"]["models"] == "fake"
    assert payload["metrics"][0]["name"] == "toy.score"
    assert payload["measurements"] == [
        {"metric": "toy.score", "labels": {"language": "id"}, "value": 0.9}
    ]


def test_runner_json_flag_prints_the_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(tmp_path, 0.9, "--json")

    report = EvalReport.model_validate_json(capsys.readouterr().out)
    assert report.run.suite == "toy"


def test_runner_rejects_unknown_suite(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["--suite", "nope", "--baseline", str(tmp_path / "b.json")], suites=_suites(0.9))

    assert raised.value.code == 2


async def test_run_suite_rejects_undeclared_metric(tmp_path: Path) -> None:
    suite = _suites(0.9, metric="toy.undeclared")["toy"]

    with pytest.raises(EvalError, match=r"toy\.undeclared"):
        await run_suite(suite, SuiteContext(models="fake", data_dir=tmp_path))


def test_smoke_suite_is_registered() -> None:
    assert "smoke" in SUITES
