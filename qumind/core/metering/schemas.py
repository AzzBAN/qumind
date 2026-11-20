"""Typed usage sources and read models for usage summaries (spec §6.3, D20, D22, D36).

A ``usage_event`` row has one of three shapes (a CHECK enforces it). ``JobUsage``,
``IndexingUsage``, and ``RequestUsage`` each carry exactly the columns of one shape, so
the wrong combination cannot be constructed.
"""

import uuid
from dataclasses import dataclass, field

from qumind.core.metering.errors import InvalidUsageSource
from qumind.core.usage_types import AttemptOutcome


@dataclass(frozen=True, slots=True)
class JobUsage:
    """Usage made by a pipeline job attempt (``job_attempt`` is 1-based)."""

    namespace_id: uuid.UUID
    job_id: uuid.UUID
    job_attempt: int

    def __post_init__(self) -> None:
        if self.job_attempt < 1:
            msg = "job_attempt must be >= 1"
            raise InvalidUsageSource(msg)


@dataclass(frozen=True, slots=True)
class IndexingUsage:
    """Usage made while indexing a document. Keys are snapshots (D22): they outlive deletes."""

    namespace_id: uuid.UUID
    document_id: uuid.UUID
    document_key: str
    collection_key: str

    def __post_init__(self) -> None:
        if not self.document_key or not self.collection_key:
            msg = "document_key and collection_key must be non-empty"
            raise InvalidUsageSource(msg)


@dataclass(frozen=True, slots=True)
class RequestUsage:
    """Usage made by a synchronous model call outside a job or indexing run (D36)."""

    namespace_id: uuid.UUID
    request_id: uuid.UUID


type UsageSourceRef = JobUsage | IndexingUsage | RequestUsage


@dataclass(frozen=True, slots=True)
class RoleUsageSummary:
    """All attempts of one role (and currency) of a job, failed attempts included (O6).

    ``input_tokens`` / ``output_tokens`` are measured (server-reported) only;
    ``estimated_input_tokens`` sums the gateway's estimates for attempts without server usage
    and is never part of the measured totals or of ``cost_micros``.
    """

    role: str
    currency: str
    attempts: int
    input_tokens: int
    output_tokens: int
    estimated_input_tokens: int
    duration_ms: int
    cost_micros: int
    outcome_counts: dict[AttemptOutcome, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class AttemptUsageSummary:
    """All model calls made by one job attempt (``job_attempt`` is 1-based), D12."""

    job_attempt: int
    model_calls: int
    input_tokens: int
    output_tokens: int
    estimated_input_tokens: int
    duration_ms: int
    cost_micros_by_currency: dict[str, int]


@dataclass(frozen=True, slots=True)
class JobUsageSummary:
    job_id: uuid.UUID
    by_role: tuple[RoleUsageSummary, ...]
    by_attempt: tuple[AttemptUsageSummary, ...] = ()

    @property
    def attempts(self) -> int:
        return sum(r.attempts for r in self.by_role)

    @property
    def input_tokens(self) -> int:
        return sum(r.input_tokens for r in self.by_role)

    @property
    def output_tokens(self) -> int:
        return sum(r.output_tokens for r in self.by_role)

    @property
    def estimated_input_tokens(self) -> int:
        return sum(r.estimated_input_tokens for r in self.by_role)

    @property
    def duration_ms(self) -> int:
        return sum(r.duration_ms for r in self.by_role)

    @property
    def cost_micros_by_currency(self) -> dict[str, int]:
        """Costs are only comparable within one currency, so totals are per currency."""
        totals: dict[str, int] = {}
        for r in self.by_role:
            totals[r.currency] = totals.get(r.currency, 0) + r.cost_micros
        return totals
