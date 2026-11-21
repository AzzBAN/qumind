"""Full suite: the smoke measurements over budget and threshold sweeps. On demand, not in CI.

Use it to tune retrieval defaults (``min_group_tokens``, ``chunks_per_topic``,
``max_distance``) and similarity thresholds, and to sign off real models:
``--suite full --models local``. It has no committed baseline; compare two runs with
``--output`` and ``--baseline``.
"""

from collections.abc import Sequence

from evals.chunking import CHUNKING_METRICS
from evals.grounding import GROUNDING_METRICS, GroundingPlan
from evals.retrieval import RETRIEVAL_METRICS, RetrievalPlan
from evals.schema import Measurement
from evals.suite import Suite, SuiteContext
from evals.suites.smoke import run_chunking, run_engine_evals

FULL_PLAN = RetrievalPlan(
    coverage_budgets=(1000, 2000, 3000, 4000),
    targeted_budgets=(800, 1500, 3000),
)
GROUNDING_FULL_PLAN = GroundingPlan(similarity_thresholds=(0.5, 0.65, 0.8))


async def run_full(context: SuiteContext) -> Sequence[Measurement]:
    chunking = await run_chunking(context)
    engine = await run_engine_evals(context, FULL_PLAN, GROUNDING_FULL_PLAN)
    return [*chunking, *engine]


FULL = Suite(
    name="full",
    description=(
        "Smoke metrics over budget and threshold sweeps, for tuning and real-model sign-off."
    ),
    metrics=CHUNKING_METRICS + RETRIEVAL_METRICS + GROUNDING_METRICS,
    run=run_full,
)
