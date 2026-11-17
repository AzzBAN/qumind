"""Client-facing usage report of one job (D12): totals, per role, and per job attempt.

Shared by ``GET job`` and the webhook payload (P1-43), so it lives in core. ``model_calls``
counts model calls; it is not the job's own attempt count.
"""

from pydantic import BaseModel, ConfigDict, Field

from qumind.core.metering.schemas import AttemptUsageSummary, JobUsageSummary, RoleUsageSummary

__all__ = [
    "AttemptUsageReport",
    "JobUsageReport",
    "RoleUsageReport",
    "build_job_usage_report",
]


class RoleUsageReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    role: str = Field(description="Model role the calls used", examples=["generator"])
    currency: str = Field(description="Currency of `cost_micros`", examples=["USD"])
    model_calls: int = Field(description="Model calls made, failed ones included", examples=[3])
    input_tokens: int = Field(description="Server-measured input tokens", examples=[1200])
    output_tokens: int = Field(description="Server-measured output tokens", examples=[340])
    estimated_input_tokens: int = Field(
        description="Estimated input tokens of calls the server did not measure; never part of "
        "`input_tokens` or the cost",
        examples=[0],
    )
    duration_ms: int = Field(description="Total call time in milliseconds", examples=[5400])
    cost_micros: int = Field(
        description="Estimated cost in millionths of `currency`, from measured tokens",
        examples=[1234],
    )
    outcome_counts: dict[str, int] = Field(
        description="Calls by outcome (`succeeded`, `timeout`, `rate_limited`, ...)",
        examples=[{"succeeded": 2, "timeout": 1}],
    )


class AttemptUsageReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    job_attempt: int = Field(
        description="The job attempt (1-based) that made the calls", examples=[1]
    )
    model_calls: int = Field(description="Model calls made by this attempt", examples=[2])
    input_tokens: int = Field(description="Measured input tokens", examples=[600])
    output_tokens: int = Field(description="Measured output tokens", examples=[120])
    estimated_input_tokens: int = Field(
        description="Estimated input tokens of unmeasured calls", examples=[0]
    )
    duration_ms: int = Field(description="Total call time in milliseconds", examples=[2400])
    cost_micros_by_currency: dict[str, int] = Field(
        description="Estimated cost of this attempt per currency, in millionths",
        examples=[{"USD": 600}],
    )


class JobUsageReport(BaseModel):
    """Usage of every attempt of the job, failed ones included (it is the true cost)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_calls: int = Field(description="Model calls made, all roles and attempts", examples=[3])
    input_tokens: int = Field(description="Measured input tokens, all roles", examples=[1200])
    output_tokens: int = Field(description="Measured output tokens, all roles", examples=[340])
    estimated_input_tokens: int = Field(
        description="Estimated input tokens of unmeasured calls", examples=[0]
    )
    duration_ms: int = Field(description="Total call time in milliseconds", examples=[5400])
    cost_micros_by_currency: dict[str, int] = Field(
        description="Estimated cost per currency, in millionths", examples=[{"USD": 1234}]
    )
    by_attempt: list[AttemptUsageReport] = Field(
        description="Breakdown per job attempt, oldest first; attempts without model calls "
        "are absent",
        examples=[[]],
    )
    by_role: list[RoleUsageReport] = Field(
        description="Breakdown per model role and currency, across all attempts",
        examples=[[]],
    )


def _role(role: RoleUsageSummary) -> RoleUsageReport:
    return RoleUsageReport(
        role=role.role,
        currency=role.currency,
        model_calls=role.attempts,
        input_tokens=role.input_tokens,
        output_tokens=role.output_tokens,
        estimated_input_tokens=role.estimated_input_tokens,
        duration_ms=role.duration_ms,
        cost_micros=role.cost_micros,
        outcome_counts={outcome.value: n for outcome, n in role.outcome_counts.items()},
    )


def _attempt(attempt: AttemptUsageSummary) -> AttemptUsageReport:
    return AttemptUsageReport(
        job_attempt=attempt.job_attempt,
        model_calls=attempt.model_calls,
        input_tokens=attempt.input_tokens,
        output_tokens=attempt.output_tokens,
        estimated_input_tokens=attempt.estimated_input_tokens,
        duration_ms=attempt.duration_ms,
        cost_micros_by_currency=dict(attempt.cost_micros_by_currency),
    )


def build_job_usage_report(summary: JobUsageSummary) -> JobUsageReport:
    return JobUsageReport(
        model_calls=summary.attempts,
        input_tokens=summary.input_tokens,
        output_tokens=summary.output_tokens,
        estimated_input_tokens=summary.estimated_input_tokens,
        duration_ms=summary.duration_ms,
        cost_micros_by_currency=summary.cost_micros_by_currency,
        by_attempt=[_attempt(a) for a in summary.by_attempt],
        by_role=[_role(r) for r in summary.by_role],
    )
