"""Integer cost math for model calls (spec §6.3, D13; plan P1-15 architect decision).

Rates are integer micros of the configured currency per 1M tokens. The cost of one event is
rounded half up exactly once: ``(in * in_rate + out * out_rate + 500_000) // 1_000_000``.
No floats, so there is no drift and Python ints cannot overflow.

Only **measured** (server-reported) tokens are priced. A failed attempt carries 0 measured
tokens plus a separate ``estimated_input_tokens``; the estimate is never priced, so it cannot
inflate reported cost (spec §6.9 metering: "Reported cost uses measured tokens").
"""

from collections.abc import Mapping

from qumind.core.config import ModelRole, ModelRoleSettings
from qumind.core.observability import get_logger
from qumind.core.usage_types import ModelCallUsage

TOKENS_PER_RATE_UNIT = 1_000_000
_HALF_UNIT = TOKENS_PER_RATE_UNIT // 2

_log = get_logger(__name__)


def round_half_up_cost_micros(
    input_tokens: int, output_tokens: int, input_rate: int, output_rate: int
) -> int:
    """Cost in micros of ``input_tokens`` / ``output_tokens`` at the given per-1M rates."""
    total = input_tokens * input_rate + output_tokens * output_rate
    return (total + _HALF_UNIT) // TOKENS_PER_RATE_UNIT


def cost_micros_for(usage: ModelCallUsage, models: Mapping[ModelRole, ModelRoleSettings]) -> int:
    """Price one attempt from measured tokens; an unconfigured rate prices as 0 and warns.

    ``None`` means "not configured" (warn, once per event and side that has tokens to price);
    ``0`` is genuinely free (no warning). Sides with no tokens never warn, so failed attempts
    (0 measured tokens) are silent.
    """
    settings = models.get(usage.role)
    input_rate = settings.input_cost_micros_per_1m_tokens if settings else None
    output_rate = settings.output_cost_micros_per_1m_tokens if settings else None
    missing = [
        side
        for side, rate, tokens in (
            ("input", input_rate, usage.input_tokens),
            ("output", output_rate, usage.output_tokens),
        )
        if rate is None and tokens > 0
    ]
    if missing:
        _log.warning(
            "cost_rate_not_configured",
            role=usage.role.value,
            model=usage.model,
            sides=missing,
        )
    return round_half_up_cost_micros(
        usage.input_tokens, usage.output_tokens, input_rate or 0, output_rate or 0
    )
