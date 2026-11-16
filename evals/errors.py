"""Eval harness errors. These are tool errors (bad data, bad suite), not engine domain errors."""


class EvalError(Exception):
    """A suite, baseline, or report is invalid; the runner exits with status 2."""


class EvalDataError(EvalError):
    """Golden data is missing or unreadable."""
