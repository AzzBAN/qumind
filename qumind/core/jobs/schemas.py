"""Job read model and submission outcome (spec §6.7)."""

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from qumind.core.jobs.models import JobStatus

__all__ = ["JobRead", "SubmitResult"]


class JobRead(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    id: uuid.UUID = Field(description="Job id")
    namespace_id: uuid.UUID = Field(description="Owning namespace")
    pipeline: str = Field(description="Pipeline name", examples=["echo"])
    idempotency_key: str = Field(description="Client-supplied key", examples=["req-1"])
    status: JobStatus = Field(description="Lifecycle status")
    input: dict[str, Any] = Field(description="Validated pipeline input")
    output: dict[str, Any] | None = Field(default=None, description="Result once succeeded")
    error: dict[str, Any] | None = Field(default=None, description="Failure once failed")
    attempts: int = Field(ge=0, description="Attempts started so far")
    started_at: datetime | None = Field(default=None, description="Start of the latest attempt")
    finished_at: datetime | None = Field(default=None, description="When it ended (UTC)")
    created_at: datetime = Field(description="Creation time (UTC)")
    updated_at: datetime = Field(description="Last change (UTC)")


@dataclass(frozen=True, slots=True)
class SubmitResult:
    """``is_duplicate`` is True when the key repeated an identical request (HTTP 200, not 202)."""

    job: JobRead
    is_duplicate: bool
