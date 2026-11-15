"""``ModelCallUsage`` invariants mirror the ``usage_event`` CHECK constraints."""

import uuid
from typing import Any

import pytest

from qumind.core.config import ModelRole
from qumind.core.usage_types import AttemptOutcome, ModelCallUsage, ModelOperation


def usage(**overrides: Any) -> ModelCallUsage:  # test builder
    fields: dict[str, Any] = {
        "call_id": uuid.uuid4(),
        "role": ModelRole.GENERATOR,
        "model": "fake-generator",
        "operation": ModelOperation.CHAT,
        "attempt": 1,
        "outcome": AttemptOutcome.SERVER_ERROR,
        "input_tokens": 0,
        "output_tokens": 0,
        "duration_ms": 10,
        "status_code": 503,
        "has_server_usage": False,
        "estimated_input_tokens": None,
        **overrides,
    }
    return ModelCallUsage(**fields)


@pytest.mark.parametrize("estimate", [None, 0, 120])
def test_estimate_allowed_without_server_usage(estimate: int | None) -> None:
    event = usage(has_server_usage=False, estimated_input_tokens=estimate)

    assert event.estimated_input_tokens == estimate


def test_measured_usage_without_estimate_is_valid() -> None:
    event = usage(
        outcome=AttemptOutcome.SUCCEEDED,
        status_code=200,
        input_tokens=12,
        output_tokens=3,
        has_server_usage=True,
    )

    assert event.estimated_input_tokens is None


def test_estimate_rejected_when_server_usage_is_present() -> None:
    with pytest.raises(ValueError, match="server usage"):
        usage(has_server_usage=True, input_tokens=12, estimated_input_tokens=12)


def test_negative_estimate_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        usage(estimated_input_tokens=-1)


def test_estimate_defaults_to_none() -> None:
    fields: dict[str, Any] = {
        "call_id": uuid.uuid4(),
        "role": ModelRole.EMBEDDER,
        "model": "fake-embedder",
        "operation": ModelOperation.EMBED,
        "attempt": 1,
        "outcome": AttemptOutcome.SUCCEEDED,
        "input_tokens": 4,
        "output_tokens": 0,
        "duration_ms": 1,
        "status_code": 200,
        "has_server_usage": True,
    }

    assert ModelCallUsage(**fields).estimated_input_tokens is None
