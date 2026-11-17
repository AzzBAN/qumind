"""Eval runner CLI: ``uv run python -m evals.run --suite smoke [--models fake|local]``.

Runs a suite, prints a summary table (or the JSON report with ``--json``), compares it with a
baseline report, and checks it against the suite's committed thresholds. Defaults depend on
``--models``: ``evals/baselines/<suite>.json`` and ``evals/thresholds/<suite>.json`` for
``fake``, ``<suite>.local.json`` for ``local``. A baseline from the other mode is refused.

Exit status: 0 pass; 1 a gated metric regressed beyond tolerance, went missing, or breached
a threshold; 2 usage, data, or environment error (e.g. no Docker for the database).

``--models fake`` (default, CI) runs every model role on the in-process fakes over loopback:
deterministic and offline. ``--models local`` uses the model roles configured for the worker
(``QUMIND_MODELS__<ROLE>__BASE_URL`` / ``__MODEL``), which must be self-hosted.

Before/after for a change: run with ``--output before.json`` on the base branch, then with
``--baseline before.json`` on the change. ``--save-baseline`` records the current numbers as
the new baseline (it still fails on a threshold breach; justify any regression in the PR).
"""

import argparse
import asyncio
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from pydantic import ValidationError

from evals.compare import compare_reports, render_summary
from evals.corpus import DEFAULT_DATA_DIR
from evals.errors import EvalError
from evals.schema import MODELS_MODES, EvalReport, ModelsMode
from evals.suite import Suite, SuiteContext, run_suite
from evals.suites import SUITES
from evals.thresholds import Breach, check_thresholds, default_thresholds_path, load_thresholds
from qumind.core.observability import configure_logging

DEFAULT_BASELINE_DIR = Path(__file__).resolve().parent / "baselines"
LOG_LEVEL = "ERROR"  # engine logs go to stderr; warnings such as unset cost rates are noise
EXIT_PASS = 0
EXIT_REGRESSION = 1
EXIT_ERROR = 2


def _parser(suites: Mapping[str, Suite]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m evals.run", description=__doc__)
    parser.add_argument("--suite", required=True, choices=sorted(suites))
    parser.add_argument(
        "--models",
        choices=MODELS_MODES,
        default="fake",
        help="fake: in-process fakes, no network (CI). local: configured self-hosted servers.",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--baseline", type=Path, help="Report to compare against.")
    parser.add_argument("--save-baseline", action="store_true", help="Write this run there.")
    parser.add_argument("--thresholds", type=Path, help="Thresholds file to check.")
    parser.add_argument("--output", type=Path, help="Also write the JSON report here.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print JSON.")
    return parser


def default_baseline_path(suite: str, models: ModelsMode) -> Path:
    suffix = "" if models == "fake" else f".{models}"
    return DEFAULT_BASELINE_DIR / f"{suite}{suffix}.json"


def _load_baseline(path: Path, models: ModelsMode) -> EvalReport | None:
    if not path.is_file():
        return None
    try:
        baseline = EvalReport.model_validate_json(path.read_bytes())
    except ValidationError as error:
        raise EvalError(f"baseline {path} is not a valid eval report: {error}") from error
    if baseline.run.models != models:
        raise EvalError(
            f"baseline {path} is from models={baseline.run.models}, this run is models={models}"
        )
    return baseline


def _write(path: Path, report: EvalReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")


def _threshold_lines(checked: int, breaches: Sequence[Breach]) -> list[str]:
    if not checked:
        return ["Thresholds: none for this suite and models mode."]
    if not breaches:
        return [f"Thresholds: {checked} checked, all met"]
    lines = [f"Thresholds: FAIL ({len(breaches)} breached)"]
    for breach in breaches:
        value = "-" if breach.value is None else f"{breach.value:.4f}"
        lines.append(f"  - {breach.key} = {value}: {breach.reason}")
    return lines


def _execute(args: argparse.Namespace, suite: Suite) -> int:
    models: ModelsMode = args.models
    baseline_path: Path = args.baseline or default_baseline_path(suite.name, models)
    baseline = _load_baseline(baseline_path, models)
    thresholds = load_thresholds(args.thresholds or default_thresholds_path(suite.name, models))
    context = SuiteContext(models=models, data_dir=args.data_dir)
    report = asyncio.run(run_suite(suite, context))
    comparison = compare_reports(baseline, report) if baseline is not None else None
    breaches = check_thresholds(thresholds, report.measurements)
    if args.output is not None:
        _write(args.output, report)
    if args.as_json:
        sys.stdout.write(report.model_dump_json(indent=2) + "\n")
    else:
        summary = [render_summary(report, comparison), *_threshold_lines(len(thresholds), breaches)]
        sys.stdout.write("\n".join(summary) + "\n")
    if args.save_baseline:
        _write(baseline_path, report)
        sys.stderr.write(f"Baseline saved to {baseline_path}\n")
    elif comparison is not None and comparison.has_regressions:
        return EXIT_REGRESSION
    return EXIT_REGRESSION if breaches else EXIT_PASS


def main(argv: Sequence[str] | None = None, *, suites: Mapping[str, Suite] = SUITES) -> int:
    args = _parser(suites).parse_args(argv)
    try:
        return _execute(args, suites[args.suite])
    except EvalError as error:
        sys.stderr.write(f"eval error: {error}\n")
        return EXIT_ERROR


if __name__ == "__main__":
    configure_logging(LOG_LEVEL, stream=sys.stderr)  # stdout carries only the report
    sys.exit(main())
