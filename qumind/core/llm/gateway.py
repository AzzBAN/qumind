"""Model gateway: role resolution, per-role concurrency caps, retries, and metering.

Every model call in Qumind goes through ``ModelGateway`` by role (spec §6.9). For each call:

- the role's URL, model name, timeout, and batch size come from configuration only;
- each HTTP attempt holds one slot of the role's ``asyncio.Semaphore`` (``max_concurrency``),
  released during backoff so other calls can proceed;
- transient failures (timeout, connection error, 429, 5xx, 408) are retried with tenacity:
  exponential backoff with jitter, ``Retry-After`` honoured up to the backoff cap, and
  ``ModelUnavailable`` once ``max_attempts`` is spent;
- 4xx (non-429) raises ``ModelRequestRejected`` and an invalid 2xx body raises
  ``ModelResponseInvalid``, both without retry;
- every attempt, including failed and cancelled ones, is reported to the ``UsageRecorder``.
  Attempts without server ``usage`` carry ``estimated_input_tokens`` from the injected
  ``TokenEstimator`` (over the message contents, or the batch texts for embeddings); measured
  attempts never carry an estimate and never call the estimator. A ``usage`` that reports
  zero prompt tokens for non-empty input counts as absent: some servers answer embeddings
  with an all-zero ``usage`` instead of omitting it.
  A recorder failure fails the call, except on a cancelled attempt: there it is logged and
  the ``CancelledError`` keeps propagating, so ``asyncio.timeout`` and ``TaskGroup`` work.

One gateway per process: ``max_concurrency`` caps are per instance, hence per process. The
total load on a model server is the cap times the number of API and worker processes.
"""

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Self

import httpx
from tenacity import AsyncRetrying, RetryCallState, retry_if_exception, stop_after_attempt
from tenacity.wait import wait_exponential_jitter

from qumind.core.config import ModelRetrySettings, ModelRole, ModelRoleSettings, Settings
from qumind.core.llm.errors import (
    ModelRequestRejected,
    ModelResponseInvalid,
    ModelRoleNotConfigured,
    ModelUnavailable,
)
from qumind.core.llm.schemas import (
    ChatCompletion,
    ChatCompletionResponse,
    ChatMessage,
    EmbeddingResponse,
    Embeddings,
    ResponseFormat,
    TokenUsage,
    WireResponse,
)
from qumind.core.llm.tokens import TokenEstimator, estimate_tokens
from qumind.core.llm.transport import AttemptError, ModelTransport
from qumind.core.llm.usage import UsageRecorder
from qumind.core.observability import get_logger, span
from qumind.core.usage_types import AttemptOutcome, ModelCallUsage, ModelOperation

type Sleep = Callable[[float], Awaitable[None]]
type Clock = Callable[[], float]
type Vector = tuple[float, ...]

CHAT_PATH: Final = "chat/completions"
EMBEDDINGS_PATH: Final = "embeddings"
CHAT_ROLES: Final = frozenset({ModelRole.GENERATOR, ModelRole.VERIFIER, ModelRole.TOPIC_EXTRACTOR})
MS_PER_S: Final = 1000

_log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class _Call[W: WireResponse, R]:
    """One logical call: what to send, how to parse it, and how to read the result."""

    role: ModelRole
    settings: ModelRoleSettings
    operation: ModelOperation
    path: str
    payload: dict[str, object]
    input_texts: tuple[str, ...]
    wire_model: type[W]
    interpret: Callable[[W], R]
    recorder: UsageRecorder
    call_id: uuid.UUID


class ModelGateway:
    def __init__(
        self,
        *,
        models: Mapping[ModelRole, ModelRoleSettings],
        retry: ModelRetrySettings,
        client: httpx.AsyncClient,
        sleep: Sleep = asyncio.sleep,
        clock: Clock = time.perf_counter,
        token_estimator: TokenEstimator = estimate_tokens,
    ) -> None:
        """``client`` is shared and owned by the caller; ``sleep``, ``clock``, and
        ``token_estimator`` (input estimates for unmeasured attempts) are seams.
        """
        self._models = dict(models)
        self._retry = retry
        self._transport = ModelTransport(client)
        self._semaphores = {r: asyncio.Semaphore(s.max_concurrency) for r, s in models.items()}
        self._sleep = sleep
        self._clock = clock
        self._estimate_tokens = token_estimator
        self._backoff = wait_exponential_jitter(
            multiplier=retry.backoff_multiplier_s,
            max=retry.backoff_max_s,
            jitter=retry.backoff_jitter_s,
        )

    @classmethod
    def from_settings(cls, settings: Settings, client: httpx.AsyncClient) -> Self:
        return cls(models=settings.models, retry=settings.model_retry, client=client)

    @property
    def retry_settings(self) -> ModelRetrySettings:
        return self._retry

    def role_settings(self, role: ModelRole) -> ModelRoleSettings:
        """The role's configuration (e.g. its ``structured_output`` capability)."""
        try:
            return self._models[role]
        except KeyError:
            raise ModelRoleNotConfigured(role) from None

    async def chat(
        self,
        role: ModelRole,
        messages: Sequence[ChatMessage],
        *,
        recorder: UsageRecorder,
        response_format: ResponseFormat | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        seed: int | None = None,
    ) -> ChatCompletion:
        """One chat completion; returns the first choice's raw content (not parsed)."""
        if role not in CHAT_ROLES:
            msg = f"{role.value} is not a chat role"
            raise ValueError(msg)
        settings = self.role_settings(role)
        payload: dict[str, object] = {
            "model": settings.model,
            "messages": [m.model_dump() for m in messages],
        }
        optional: dict[str, object | None] = {
            "response_format": response_format.model_dump(by_alias=True, exclude_none=True)
            if response_format
            else None,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
        }
        payload.update({k: v for k, v in optional.items() if v is not None})
        call = _Call(
            role=role,
            settings=settings,
            operation=ModelOperation.CHAT,
            path=CHAT_PATH,
            payload=payload,
            input_texts=tuple(m.content for m in messages),
            wire_model=ChatCompletionResponse,
            interpret=lambda wire: _read_chat(wire, settings.model),
            recorder=recorder,
            call_id=uuid.uuid4(),
        )
        return await self._run(call)

    async def embed(self, texts: Sequence[str], *, recorder: UsageRecorder) -> Embeddings:
        """Embed ``texts`` with the embedder role, in batches of the role's ``batch_size``.

        Batches run concurrently under the role's cap; vectors come back in input order.
        Each batch is its own metered call. All vectors share one dimension.
        """
        settings = self.role_settings(ModelRole.EMBEDDER)
        if not texts:
            return Embeddings(model=settings.model, vectors=())
        size = settings.batch_size
        batches = [list(texts[i : i + size]) for i in range(0, len(texts), size)]
        try:
            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(self._embed_batch(b, recorder)) for b in batches]
        except ExceptionGroup as group_error:
            # Batches raise plain errors; the TaskGroup cancelled the rest after the first.
            first = group_error.exceptions[0]
            raise first from first.__cause__
        vectors = tuple(v for task in tasks for v in task.result())
        if len({len(v) for v in vectors}) != 1:
            raise ModelResponseInvalid(ModelRole.EMBEDDER)
        return Embeddings(model=settings.model, vectors=vectors)

    async def _embed_batch(self, batch: list[str], recorder: UsageRecorder) -> tuple[Vector, ...]:
        settings = self.role_settings(ModelRole.EMBEDDER)
        call = _Call(
            role=ModelRole.EMBEDDER,
            settings=settings,
            operation=ModelOperation.EMBED,
            path=EMBEDDINGS_PATH,
            payload={"model": settings.model, "input": batch},
            input_texts=tuple(batch),
            wire_model=EmbeddingResponse,
            interpret=lambda wire: _read_embeddings(wire, len(batch)),
            recorder=recorder,
            call_id=uuid.uuid4(),
        )
        return await self._run(call)

    # -- retry loop ----------------------------------------------------------------------

    async def _run[W: WireResponse, R](self, call: _Call[W, R]) -> R:
        retrying = AsyncRetrying(
            stop=stop_after_attempt(self._retry.max_attempts),
            wait=self._wait,
            retry=retry_if_exception(_is_transient),
            sleep=self._sleep,
            reraise=True,
        )
        attempt_number = 0
        try:
            with span(
                "model.call",
                role=call.role.value,
                model=call.settings.model,
                operation=str(call.operation),
            ):
                async for attempt in retrying:
                    with attempt:
                        attempt_number = attempt.retry_state.attempt_number
                        return await self._attempt(call, attempt_number)
        except AttemptError as failure:
            raise _domain_error(call.role, failure, attempt_number) from failure
        msg = "tenacity stopped without a result or an exception"  # pragma: no cover
        raise AssertionError(msg)  # pragma: no cover

    def _wait(self, state: RetryCallState) -> float:
        failure = state.outcome.exception() if state.outcome is not None else None
        if isinstance(failure, AttemptError) and failure.retry_after_s is not None:
            return min(failure.retry_after_s, self._retry.backoff_max_s)
        return float(self._backoff(state))

    async def _attempt[W: WireResponse, R](self, call: _Call[W, R], attempt: int) -> R:
        outcome = AttemptOutcome.ERROR
        status_code: int | None = None
        usage: TokenUsage | None = None
        started: float | None = None
        finished = 0.0
        try:
            async with self._semaphores[call.role]:
                started = self._clock()
                try:
                    reply = await self._transport.post(
                        call.settings, call.path, call.payload, call.wire_model
                    )
                finally:
                    finished = self._clock()
            status_code, usage = reply.status_code, reply.body.usage
            result = call.interpret(reply.body)
            outcome = AttemptOutcome.SUCCEEDED
            return result
        except AttemptError as failure:
            outcome = failure.outcome
            status_code = failure.status_code or status_code
            raise
        except asyncio.CancelledError:
            outcome = AttemptOutcome.CANCELLED
            raise
        finally:
            # An attempt cancelled while queued for a slot never reached the server.
            if started is not None:
                duration_ms = max(0, round((finished - started) * MS_PER_S))
                if outcome is AttemptOutcome.CANCELLED:
                    await self._report_cancelled(call, attempt, duration_ms)
                else:
                    await self._report(call, attempt, outcome, status_code, usage, duration_ms)

    async def _report_cancelled[W: WireResponse, R](
        self, call: _Call[W, R], attempt: int, duration_ms: int
    ) -> None:
        """Report a cancelled attempt without replacing the in-flight ``CancelledError``.

        A recorder exception raised here would supersede the cancellation and break
        ``asyncio.timeout`` / ``TaskGroup``; it is logged (type only, no payload) instead.
        """
        try:
            await self._report(call, attempt, AttemptOutcome.CANCELLED, None, None, duration_ms)
        except Exception as exc:  # any recorder failure: logged, not swallowed
            _log.error(
                "model_usage_record_failed",
                role=call.role.value,
                model=call.settings.model,
                operation=call.operation.value,
                attempt=attempt,
                outcome=AttemptOutcome.CANCELLED.value,
                call_id=str(call.call_id),
                error_type=type(exc).__name__,
            )

    async def _report[W: WireResponse, R](
        self,
        call: _Call[W, R],
        attempt: int,
        outcome: AttemptOutcome,
        status_code: int | None,
        usage: TokenUsage | None,
        duration_ms: int,
    ) -> None:
        measured = _measured_usage(usage, call.input_texts)
        event = ModelCallUsage(
            call_id=call.call_id,
            role=call.role,
            model=call.settings.model,
            operation=call.operation,
            attempt=attempt,
            outcome=outcome,
            input_tokens=measured.prompt_tokens if measured else 0,
            output_tokens=measured.completion_tokens if measured else 0,
            duration_ms=duration_ms,
            status_code=status_code,
            has_server_usage=measured is not None,
            estimated_input_tokens=None if measured is not None else self._estimate_input(call),
        )
        if not event.is_success:
            _log_failed_attempt(event)
        await call.recorder.record(event)

    def _estimate_input[W: WireResponse, R](self, call: _Call[W, R]) -> int:
        return sum(self._estimate_tokens(text) for text in call.input_texts)


# --- helpers ----------------------------------------------------------------------------


def _measured_usage(usage: TokenUsage | None, input_texts: Sequence[str]) -> TokenUsage | None:
    """The server's ``usage`` when it is a measurement, else ``None``.

    Zero prompt tokens for non-empty input is not one: the server did not count. The whole
    ``usage`` is then dropped, so measured and estimated tokens are never mixed in one event.
    """
    if usage is None or (usage.prompt_tokens == 0 and any(input_texts)):
        return None
    return usage


def _is_transient(error: BaseException) -> bool:
    return isinstance(error, AttemptError) and error.is_transient


def _domain_error(role: ModelRole, failure: AttemptError, attempts: int) -> Exception:
    if failure.is_transient:
        return ModelUnavailable(role, attempts=attempts)
    if failure.outcome is AttemptOutcome.REJECTED and failure.status_code is not None:
        return ModelRequestRejected(role, status_code=failure.status_code)
    return ModelResponseInvalid(role)


def _log_failed_attempt(event: ModelCallUsage) -> None:
    _log.warning(
        "model_attempt_failed",
        role=event.role.value,
        model=event.model,
        operation=event.operation.value,
        attempt=event.attempt,
        outcome=event.outcome.value,
        status_code=event.status_code,
        duration_ms=event.duration_ms,
        call_id=str(event.call_id),
    )


def _read_chat(wire: ChatCompletionResponse, model: str) -> ChatCompletion:
    choice = wire.choices[0]
    if choice.message.content is None:
        raise AttemptError(AttemptOutcome.MALFORMED_RESPONSE)
    usage = wire.usage
    return ChatCompletion(
        content=choice.message.content,
        finish_reason=choice.finish_reason,
        model=model,
        input_tokens=usage.prompt_tokens if usage else 0,
        output_tokens=usage.completion_tokens if usage else 0,
    )


def _read_embeddings(wire: EmbeddingResponse, expected: int) -> tuple[Vector, ...]:
    """Order by ``index``; require exactly one vector per input and a single dimension."""
    by_index = {item.index: item.embedding for item in wire.data}
    is_complete = len(wire.data) == expected and set(by_index) == set(range(expected))
    if not is_complete or len({len(v) for v in by_index.values()}) != 1:
        raise AttemptError(AttemptOutcome.MALFORMED_RESPONSE)
    return tuple(tuple(by_index[i]) for i in range(expected))
