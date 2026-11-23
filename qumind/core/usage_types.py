"""Value types shared by the model gateway and metering (spec §6.3, §6.9, D12).

Layer 0 of ``core``: ``llm`` defines the ``UsageRecorder`` Protocol and ``metering`` implements
it, and both need these types, so they live below both. Imports only ``core.config``.
"""

import uuid
from dataclasses import dataclass
from enum import StrEnum

from qumind.core.config import ModelRole


class ModelOperation(StrEnum):
    CHAT = "chat"
    EMBED = "embed"


class AttemptOutcome(StrEnum):
    SUCCEEDED = "succeeded"
    TIMEOUT = "timeout"
    TRANSPORT_ERROR = "transport_error"
    RATE_LIMITED = "rate_limited"
    SERVER_ERROR = "server_error"
    REJECTED = "rejected"
    MALFORMED_RESPONSE = "malformed_response"
    CANCELLED = "cancelled"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class ModelCallUsage:
    """One attempt of one model call.

    ``call_id`` groups the attempts of a logical call (``attempt`` is 1-based within it).
    Tokens come from the server's ``usage`` field; when it is absent (any failed attempt, a
    server that omits it, or one that reports zero prompt tokens for non-empty input) they
    are 0 and ``has_server_usage`` is ``False``, and
    ``estimated_input_tokens`` carries the gateway's estimate of the prompt instead. Measured
    and estimated tokens are never mixed: an estimate is only allowed without server usage,
    and must be non-negative (mirrors the ``usage_event`` CHECK constraints). ``duration_ms``
    is wall time of the attempt, excluding backoff and time spent waiting for the role's
    concurrency slot.
    """

    call_id: uuid.UUID
    role: ModelRole
    model: str
    operation: ModelOperation
    attempt: int
    outcome: AttemptOutcome
    input_tokens: int
    output_tokens: int
    duration_ms: int
    status_code: int | None
    has_server_usage: bool
    estimated_input_tokens: int | None = None

    def __post_init__(self) -> None:
        estimate = self.estimated_input_tokens
        if estimate is None:
            return
        if self.has_server_usage:
            msg = "estimated_input_tokens is only allowed without server usage"
            raise ValueError(msg)
        if estimate < 0:
            msg = "estimated_input_tokens must be non-negative"
            raise ValueError(msg)

    @property
    def is_success(self) -> bool:
        return self.outcome is AttemptOutcome.SUCCEEDED
