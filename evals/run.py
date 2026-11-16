"""Eval runner CLI: ``uv run python -m evals.run --suite smoke``.

Runs a suite, prints a summary (or the JSON report with ``--json``), and compares it with a
baseline report (default ``evals/baselines/<suite>.json``). Exit status: 0 pass, 1 a gated
metric regressed beyond tolerance or went missing, 2 usage or data error.

Before/after for a change: run with ``--output before.json`` on the base branch, then with
``--baseline before.json`` on the change. ``--save-baseline`` records the current numbers as
the new baseline (exit 0 even if they regressed: saving accepts them; justify it in the PR).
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
from evals.schema import EvalReport
from evals.suite import Suite, SuiteContext, run_suite
from evals.suites import SUITES

DEFAULT_BASELINE_DIR = Path(__file__).resolve().parent / "baselines"
EXIT_PASS = 0
EXIT_REGRESSION = 1
EXIT_ERROR = 2


def _parser(suites: Mapping[str, Suite]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m evals.run", description=__doc__)
    parser.add_argument("--suite", required=True, choices=sorted(suites))
    parser.add_argument(
        "--models",
        choices=["fake"],
        default="fake",
        help="Model backend. Only 'fake' (tests.fakes, no network) exists until P1-47.",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--baseline", type=Path, help="Report to compare against.")
    parser.add_argument("--save-baseline", action="store_true", help="Write this run there.")
    parser.add_argument("--output", type=Path, help="Also write the JSON report here.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print JSON.")
    return parser


def _load_baseline(path: Path) -> EvalReport | None:
    if not path.is_file():
        return None
    try:
        return EvalReport.model_validate_json(path.read_bytes())
    except ValidationError as error:
        raise EvalError(f"baseline {path} is not a valid eval report: {error}") from error


def _write(path: Path, report: EvalReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")


def _execute(args: argparse.Namespace, suite: Suite) -> int:
    context = SuiteContext(models=args.models, data_dir=args.data_dir)
    report = asyncio.run(run_suite(suite, context))
    baseline_path: Path = args.baseline or DEFAULT_BASELINE_DIR / f"{suite.name}.json"
    baseline = _load_baseline(baseline_path)
    comparison = compare_reports(baseline, report) if baseline is not None else None
    if args.output is not None:
        _write(args.output, report)
    output = (
        report.model_dump_json(indent=2) if args.as_json else render_summary(report, comparison)
    )
    sys.stdout.write(output + "\n")
    if args.save_baseline:
        _write(baseline_path, report)
        sys.stderr.write(f"Baseline saved to {baseline_path}\n")
        return EXIT_PASS
    if comparison is not None and comparison.has_regressions:
        return EXIT_REGRESSION
    return EXIT_PASS


def main(argv: Sequence[str] | None = None, *, suites: Mapping[str, Suite] = SUITES) -> int:
    args = _parser(suites).parse_args(argv)
    try:
        return _execute(args, suites[args.suite])
    except EvalError as error:
        sys.stderr.write(f"eval error: {error}\n")
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
