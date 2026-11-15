"""Integer cost math and the not-configured-rate warning."""

import uuid

import pytest
from structlog.testing import capture_logs

from qumind.core.config import ModelRole, ModelRoleSettings
from qumind.core.metering.cost import cost_micros_for, round_half_up_cost_micros
from qumind.core.usage_types import AttemptOutcome, ModelCallUsage, ModelOperation


def _models(input_rate: int | None, output_rate: int | None) -> dict[ModelRole, ModelRoleSettings]:
    return {
        ModelRole.GENERATOR: ModelRoleSettings.model_validate(
            {
                "base_url": "http://gen.local/v1",
                "model": "gen-model",
                "input_cost_micros_per_1m_tokens": input_rate,
                "output_cost_micros_per_1m_tokens": output_rate,
            }
        )
    }


def _usage(
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    outcome: AttemptOutcome = AttemptOutcome.SUCCEEDED,
    has_server_usage: bool = True,
    estimated: int | None = None,
    role: ModelRole = ModelRole.GENERATOR,
) -> ModelCallUsage:
    return ModelCallUsage(
        call_id=uuid.uuid4(),
        role=role,
        model="gen-model",
        operation=ModelOperation.CHAT,
        attempt=1,
        outcome=outcome,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        duration_ms=5,
        status_code=200,
        has_server_usage=has_server_usage,
        estimated_input_tokens=estimated,
    )


@pytest.mark.parametrize(
    ("tokens_in", "tokens_out", "rate_in", "rate_out", "expected"),
    [
        (0, 0, 100, 100, 0),
        (1, 0, 500_000, 0, 1),  # exactly .5 rounds up
        (1, 0, 499_999, 0, 0),  # just below .5 rounds down
        (3, 0, 500_000, 0, 2),  # 1.5 -> 2
        (1_000_000, 1_000_000, 150_000, 600_000, 750_000),
        (1, 1, 400_000, 100_000, 1),  # one rounding on the sum (0.5), not per side
    ],
)
def test_cost_is_integer_and_rounds_half_up(
    tokens_in: int, tokens_out: int, rate_in: int, rate_out: int, expected: int
) -> None:
    cost = round_half_up_cost_micros(tokens_in, tokens_out, rate_in, rate_out)

    assert cost == expected
    assert type(cost) is int


def test_large_token_counts_do_not_overflow() -> None:
    tokens = 10**12
    rate = 10**9

    cost = round_half_up_cost_micros(tokens, tokens, rate, rate)

    assert cost == 2 * tokens * rate // 1_000_000


def test_cost_uses_configured_role_rates() -> None:
    usage = _usage(input_tokens=2_000_000, output_tokens=1_000_000)

    assert cost_micros_for(usage, _models(100_000, 300_000)) == 500_000


def test_unknown_model_rate_records_zero_cost_with_warning() -> None:
    usage = _usage(input_tokens=1000, output_tokens=10)

    with capture_logs() as logs:
        cost = cost_micros_for(usage, _models(None, None))

    assert cost == 0
    warnings = [e for e in logs if e["event"] == "cost_rate_not_configured"]
    assert len(warnings) == 1
    assert warnings[0]["log_level"] == "warning"
    assert warnings[0]["role"] == "generator"
    assert warnings[0]["model"] == "gen-model"
    assert set(warnings[0]) <= {"event", "log_level", "role", "model", "sides"}


def test_role_missing_from_config_records_zero_cost_with_warning() -> None:
    usage = _usage(input_tokens=5, role=ModelRole.VERIFIER)

    with capture_logs() as logs:
        cost = cost_micros_for(usage, _models(1, 1))

    assert cost == 0
    assert [e["event"] for e in logs] == ["cost_rate_not_configured"]


def test_zero_rate_is_free_and_does_not_warn() -> None:
    usage = _usage(input_tokens=1000, output_tokens=1000)

    with capture_logs() as logs:
        cost = cost_micros_for(usage, _models(0, 0))

    assert cost == 0
    assert logs == []


def test_estimate_is_not_priced_as_measured_tokens() -> None:
    usage = _usage(outcome=AttemptOutcome.TIMEOUT, has_server_usage=False, estimated=5_000_000)

    with capture_logs() as logs:
        cost = cost_micros_for(usage, _models(1_000_000, 1_000_000))

    assert cost == 0
    assert logs == []


def test_missing_output_rate_still_prices_input_without_output_tokens() -> None:
    usage = _usage(input_tokens=1_000_000)

    with capture_logs() as logs:
        cost = cost_micros_for(usage, _models(200_000, None))

    assert cost == 200_000
    assert logs == []
