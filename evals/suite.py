"""Suite contract: a named set of declared metrics and an async ``run`` returning measurements."""

import time
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from evals.database import DatabaseProvider, ephemeral_postgres
from evals.errors import EvalError
from evals.metrics import round_metric
from evals.schema import EvalReport, Measurement, MetricSpec, ModelsMode, RunInfo

_MS_PER_SECOND = 1000


@dataclass(frozen=True, slots=True)
class SuiteContext:
    """What every suite receives.

    ``models`` selects the model backend (``fake`` or ``local``). ``database`` provides the
    throwaway database model-backed parts index into (default: an ephemeral container).
    """

    models: ModelsMode
    data_dir: Path
    database: DatabaseProvider = field(default=ephemeral_postgres)


type SuiteRun = Callable[[SuiteContext], Awaitable[Sequence[Measurement]]]


@dataclass(frozen=True, slots=True)
class Suite:
    name: str
    description: str
    metrics: tuple[MetricSpec, ...]
    run: SuiteRun


def _check(suite: Suite, measurements: Sequence[Measurement]) -> None:
    declared = {spec.name for spec in suite.metrics}
    undeclared = sorted({m.metric for m in measurements} - declared)
    if undeclared:
        raise EvalError(f"suite {suite.name!r} measured undeclared metrics: {undeclared}")
    repeated = sorted(key for key, n in Counter(m.key for m in measurements).items() if n > 1)
    if repeated:
        raise EvalError(f"suite {suite.name!r} measured the same slice twice: {repeated}")


async def run_suite(suite: Suite, context: SuiteContext) -> EvalReport:
    """Run, validate, round, and sort, so the same inputs give the same report body."""
    started_at = datetime.now(UTC)
    started = time.perf_counter()
    measurements = await suite.run(context)
    duration_ms = int((time.perf_counter() - started) * _MS_PER_SECOND)
    _check(suite, measurements)
    ordered = sorted(
        (m.model_copy(update={"value": round_metric(m.value)}) for m in measurements),
        key=lambda m: m.key,
    )
    return EvalReport(
        run=RunInfo(
            suite=suite.name,
            models=context.models,
            started_at=started_at,
            duration_ms=duration_ms,
        ),
        metrics=suite.metrics,
        measurements=tuple(ordered),
    )
