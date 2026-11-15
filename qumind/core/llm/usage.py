"""Usage reporting contract between the gateway and metering (spec §6.3, §6.9, D12).

The gateway reports **every attempt** of every model call, failed or cancelled ones
included, to a ``UsageRecorder``. ``core.metering`` implements the recorder (P1-18) and binds
it to a job or indexing source; the gateway never imports metering (plan B24). Cost is not
computed here: the recorder prices tokens with the configured integer rates.
"""

from typing import Protocol

from qumind.core.usage_types import AttemptOutcome, ModelCallUsage

TRANSIENT_OUTCOMES: frozenset[AttemptOutcome] = frozenset(
    {
        AttemptOutcome.TIMEOUT,
        AttemptOutcome.TRANSPORT_ERROR,
        AttemptOutcome.RATE_LIMITED,
        AttemptOutcome.SERVER_ERROR,
    }
)


class UsageRecorder(Protocol):
    """Sink for per-attempt usage. Errors propagate: a call that cannot be metered fails.

    One exception: a recorder bound to a purging or missing namespace may log and drop the
    row, because purge deletes that namespace's usage rows anyway. All other failures
    still propagate.
    """

    async def record(self, usage: ModelCallUsage) -> None: ...
