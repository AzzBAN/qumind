"""``JobUsageReport``: totals, per-role and per-attempt breakdown (D12)."""

import uuid

from qumind.core.metering.report import build_job_usage_report
from qumind.core.metering.schemas import AttemptUsageSummary, JobUsageSummary, RoleUsageSummary
from qumind.core.usage_types import AttemptOutcome


def _summary() -> JobUsageSummary:
    return JobUsageSummary(
        job_id=uuid.uuid4(),
        by_role=(
            RoleUsageSummary(
                role="generator",
                currency="USD",
                attempts=3,
                input_tokens=300,
                output_tokens=30,
                estimated_input_tokens=5,
                duration_ms=90,
                cost_micros=700,
                outcome_counts={AttemptOutcome.SUCCEEDED: 2, AttemptOutcome.TIMEOUT: 1},
            ),
        ),
        by_attempt=(
            AttemptUsageSummary(1, 2, 100, 10, 5, 40, {"USD": 200}),
            AttemptUsageSummary(2, 1, 200, 20, 0, 50, {"USD": 500}),
        ),
    )


def test_report_names_model_calls_and_lists_every_job_attempt() -> None:
    report = build_job_usage_report(_summary())

    assert report.model_calls == 3
    assert [a.job_attempt for a in report.by_attempt] == [1, 2]
    assert report.by_attempt[0].model_calls == 2
    assert report.by_attempt[1].cost_micros_by_currency == {"USD": 500}
    assert report.by_role[0].model_calls == 3
    assert report.by_role[0].outcome_counts == {"succeeded": 2, "timeout": 1}
    assert report.cost_micros_by_currency == {"USD": 700}


def test_report_fields_do_not_use_the_word_attempts_for_model_calls() -> None:
    fields = set(build_job_usage_report(_summary()).model_dump())

    assert "attempts" not in fields
