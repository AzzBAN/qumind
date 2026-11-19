"""Webhook payload models (A5, spec §6.7). Part of the public contract: versioned, additive.

A new payload shape gets a new model (``WebhookPayloadV2``) and ``version``; ``v1`` only ever
gains optional fields. ``docs/webhooks/v1.json`` is the committed JSON schema of this model.
"""

import uuid
from datetime import datetime
from typing import Any, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from qumind.core.metering.report import JobUsageReport

__all__ = ["WEBHOOK_EVENT", "WEBHOOK_VERSION", "WebhookPayloadV1"]

WEBHOOK_EVENT: Final = "job.completed"
WEBHOOK_VERSION: Final = 1


class WebhookPayloadV1(BaseModel):
    """Sent once a job reaches `succeeded` or `failed`. Delivery is at least once."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event: Literal["job.completed"] = Field(
        description="Event name; the same for both terminal statuses", examples=["job.completed"]
    )
    version: Literal[1] = Field(description="Payload version", examples=[1])
    delivery_id: uuid.UUID = Field(
        description="Stable across retries of one delivery; dedupe on this or `job_id`",
        examples=["3f1c9b52-0d3e-4a57-9a53-8f1d0a0b6c11"],
    )
    job_id: uuid.UUID = Field(
        description="The job that finished", examples=["7d4e2a10-5b6c-4f3a-8d2e-1c9b0a7e4f22"]
    )
    namespace: str = Field(description="External key of the job's namespace", examples=["org-42"])
    pipeline: str = Field(description="Pipeline that ran", examples=["grounded_generation"])
    status: Literal["succeeded", "failed"] = Field(
        description="Terminal job status", examples=["succeeded"]
    )
    output: dict[str, Any] | None = Field(
        description="Pipeline output; set when `status` is `succeeded`, otherwise null"
    )
    error: dict[str, Any] | None = Field(
        description="`{code, message, data?}`; set when `status` is `failed`, otherwise null"
    )
    usage: JobUsageReport = Field(description="Model usage of every attempt, failed ones included")
    occurred_at: datetime = Field(
        description="When the job finished (ISO 8601, UTC)", examples=["2026-11-15T10:00:00Z"]
    )

    @model_validator(mode="after")
    def _check_result_matches_status(self) -> Self:
        if self.status == "succeeded" and (self.output is None or self.error is not None):
            raise ValueError("a succeeded payload carries output and no error")
        if self.status == "failed" and (self.error is None or self.output is not None):
            raise ValueError("a failed payload carries error and no output")
        return self
