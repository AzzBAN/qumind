"""Webhook v1 payload: validation rules and the committed JSON schema snapshot (A5)."""

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from qumind.core.jobs.webhook_export import SNAPSHOT_PATH, build_schema, render
from qumind.core.jobs.webhook_schemas import WebhookPayloadV1
from qumind.core.metering.report import JobUsageReport

USAGE = JobUsageReport(
    model_calls=0,
    input_tokens=0,
    output_tokens=0,
    estimated_input_tokens=0,
    duration_ms=0,
    cost_micros_by_currency={},
    by_attempt=[],
    by_role=[],
)


def _payload(**changes: Any) -> WebhookPayloadV1:  # test builder
    values: dict[str, Any] = {
        "event": "job.completed",
        "version": 1,
        "delivery_id": uuid.uuid4(),
        "job_id": uuid.uuid4(),
        "namespace": "org-1",
        "pipeline": "echo",
        "status": "succeeded",
        "output": {"x": 1},
        "error": None,
        "usage": USAGE,
        "occurred_at": datetime(2026, 11, 17, tzinfo=UTC),
    }
    return WebhookPayloadV1(**(values | changes))


def test_payload_matches_v1_schema_snapshot() -> None:
    assert SNAPSHOT_PATH.read_text() == render(build_schema()), (
        "docs/webhooks/v1.json is stale; run `uv run python -m qumind.core.jobs.webhook_export`"
    )


def test_succeeded_payload_carries_output_and_no_error() -> None:
    payload = _payload()

    assert (payload.output, payload.error) == ({"x": 1}, None)


def test_failed_payload_carries_error_and_no_output() -> None:
    payload = _payload(status="failed", output=None, error={"code": "x", "message": "m"})

    assert (payload.output, payload.error) == (None, {"code": "x", "message": "m"})


@pytest.mark.parametrize(
    "changes",
    [
        {"error": {"code": "x", "message": "m"}},
        {"output": None},
        {"status": "failed"},
        {"status": "failed", "output": None},
        {"status": "cancelled"},
        {"event": "job.other"},
        {"version": 2},
    ],
    ids=[
        "succeeded_with_error",
        "succeeded_without_output",
        "failed_with_output",
        "failed_without_error",
        "cancelled_status",
        "unknown_event",
        "unknown_version",
    ],
)
def test_invalid_payload_is_rejected(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _payload(**changes)


def test_payload_json_has_the_contract_fields() -> None:
    payload = _payload()

    keys = set(payload.model_dump(mode="json"))

    assert keys == {
        "event",
        "version",
        "delivery_id",
        "job_id",
        "namespace",
        "pipeline",
        "status",
        "output",
        "error",
        "usage",
        "occurred_at",
    }


def _all_objects(node: object) -> list[dict[str, object]]:
    found: list[dict[str, object]] = []
    if isinstance(node, dict):
        found.append(node)
        for value in node.values():
            found.extend(_all_objects(value))
    elif isinstance(node, list):
        for item in node:
            found.extend(_all_objects(item))
    return found


def test_exported_schema_lets_receivers_ignore_unknown_fields() -> None:
    schema = build_schema()

    closed = [n for n in _all_objects(schema) if n.get("additionalProperties") is False]

    assert closed == []


def test_internal_payload_construction_still_forbids_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        _payload(surprise=1)
