"""Full suite: the smoke measurements over a sweep of budgets. On demand, not in CI.

Use it to tune retrieval defaults (``min_group_tokens``, ``chunks_per_topic``,
``max_distance``) and to sign off real models: ``--suite full --models local``. It has no
committed baseline; compare two runs with ``--output`` and ``--baseline``.
"""

from collections.abc import Sequence

from evals.chunking import CHUNKING_METRICS
from evals.retrieval import RETRIEVAL_METRICS, RetrievalPlan, measure_retrieval
from evals.schema import Measurement
from evals.suite import Suite, SuiteContext
from evals.suites.smoke import run_chunking

FULL_PLAN = RetrievalPlan(
    coverage_budgets=(1000, 2000, 3000, 4000),
    targeted_budgets=(800, 1500, 3000),
)


async def run_full(context: SuiteContext) -> Sequence[Measurement]:
    chunking = await run_chunking(context)
    return [*chunking, *await measure_retrieval(context, FULL_PLAN)]


FULL = Suite(
    name="full",
    description="Smoke metrics over budget sweeps, for tuning and real-model sign-off.",
    metrics=CHUNKING_METRICS + RETRIEVAL_METRICS,
    run=run_full,
)
