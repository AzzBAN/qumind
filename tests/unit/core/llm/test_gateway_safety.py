"""Gateway safety: server auth, redirects, cancellation with a failing recorder, slot release."""

import asyncio
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx
import pytest
from structlog.testing import capture_logs

from qumind.core.config import ModelRole
from qumind.core.llm.errors import ModelRequestRejected, ModelUnavailable
from qumind.core.llm.gateway import ModelGateway
from qumind.core.llm.schemas import ChatMessage
from qumind.core.usage_types import AttemptOutcome, ModelCallUsage
from tests.fakes.model_server import DEFAULT_BASE_URL, FakeModelServer, HttpError, Redirect, Timeout
from tests.unit.core.llm.conftest import (
    EMBEDDER_MODEL,
    GENERATOR_MODEL,
    NO_JITTER_RETRY,
    RecordingRecorder,
    default_models,
    make_gateway,
    role,
)

API_KEY = "fake-server-key-7f3a9c"
PROMPT_TEXT = "Sebutkan tiga pulau terbesar di Indonesia."
RECORDER_ERROR_TEXT = "ledger unavailable: INSERT INTO usage_event"
MESSAGES = (ChatMessage(role="user", content=PROMPT_TEXT),)
REDIRECT_TARGET = "http://elsewhere.invalid/v1/chat/completions"
TEST_DEADLINE_S = 2.0


def messages(text: str) -> tuple[ChatMessage, ...]:
    return (ChatMessage(role="user", content=text),)


def exception_chain(error: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None:
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


@dataclass
class FailOnCancelledRecorder:
    """Records every attempt but raises when asked to record a cancelled one."""

    events: list[ModelCallUsage] = field(default_factory=list)

    async def record(self, usage: ModelCallUsage) -> None:
        self.events.append(usage)
        if usage.outcome is AttemptOutcome.CANCELLED:
            raise RuntimeError(RECORDER_ERROR_TEXT)


# --- R2: server auth ------------------------------------------------------------------


async def test_api_key_is_sent_as_bearer_per_request_only_for_its_role(
    server: FakeModelServer, recorder: RecordingRecorder
) -> None:
    models = default_models(generator=role(GENERATOR_MODEL, api_key=API_KEY))
    async with server.client(timeout=None) as client:
        gateway = make_gateway(client, models)

        await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)
        await gateway.chat(ModelRole.VERIFIER, MESSAGES, recorder=recorder)

        assert "authorization" not in client.headers
    assert [r.authorization for r in server.requests] == [f"Bearer {API_KEY}", None]


async def test_api_key_is_sent_on_embedding_requests(
    server: FakeModelServer, recorder: RecordingRecorder
) -> None:
    models = default_models(embedder=role(EMBEDDER_MODEL, api_key=API_KEY, batch_size=1))
    async with server.client(timeout=None) as client:
        gateway = make_gateway(client, models)

        await gateway.embed(["satu", "dua"], recorder=recorder)

    assert [r.authorization for r in server.requests] == [f"Bearer {API_KEY}"] * 2


def _refuse(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)


@pytest.mark.parametrize(
    ("fault", "expected"),
    [
        (HttpError(401, "bad key"), ModelRequestRejected),
        (HttpError(503, "down"), ModelUnavailable),
        (_refuse, ModelUnavailable),
    ],
    ids=["rejected", "server-error", "connect-error"],
)
async def test_api_key_never_appears_in_errors_or_logs(
    server: FakeModelServer,
    recorder: RecordingRecorder,
    fault: HttpError | Callable[[httpx.Request], httpx.Response],
    expected: type[Exception],
) -> None:
    models = default_models(generator=role(GENERATOR_MODEL, api_key=API_KEY))
    if isinstance(fault, HttpError):
        server.script(GENERATOR_MODEL, *[fault] * NO_JITTER_RETRY.max_attempts)
        client = server.client(timeout=None)
    else:
        client = httpx.AsyncClient(transport=httpx.MockTransport(fault))

    async with client:
        gateway = make_gateway(client, models)
        with capture_logs() as logs, pytest.raises(expected) as exc_info:
            await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)

    error = exc_info.value
    rendered = [
        "".join(traceback.format_exception(error)),
        repr(logs),
        repr(recorder.events),
        *(repr(e) for e in exception_chain(error)),
        *(repr(vars(e)) for e in exception_chain(error)),
    ]
    assert all(API_KEY not in text for text in rendered)
    assert error.data is not None
    assert API_KEY not in repr(error.data)


# --- R3: redirects are never followed -------------------------------------------------


@pytest.mark.parametrize("status_code", [302, 307, 308])
async def test_redirect_is_rejected_without_following_even_on_a_following_client(
    server: FakeModelServer, recorder: RecordingRecorder, status_code: int
) -> None:
    server.script(GENERATOR_MODEL, Redirect(status_code, REDIRECT_TARGET))
    sent: list[httpx.Request] = []

    async def capture(request: httpx.Request) -> None:
        sent.append(request)

    async with httpx.AsyncClient(
        base_url=DEFAULT_BASE_URL,
        transport=server.transport(),
        follow_redirects=True,
        event_hooks={"request": [capture]},
    ) as client:
        gateway = make_gateway(client)

        with pytest.raises(ModelRequestRejected) as exc_info:
            await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)

    assert exc_info.value.status_code == status_code
    assert len(server.requests) == 1
    assert len(sent) == 1
    assert [(e.outcome, e.status_code) for e in recorder.events] == [
        (AttemptOutcome.REJECTED, status_code)
    ]


# --- R4: cancellation survives a failing recorder -------------------------------------


async def test_cancelled_attempt_with_failing_recorder_still_propagates_cancellation(
    server: FakeModelServer, client: httpx.AsyncClient
) -> None:
    server.script(GENERATOR_MODEL, Timeout())
    recorder = FailOnCancelledRecorder()
    gateway = make_gateway(client)

    with capture_logs() as logs, pytest.raises(TimeoutError):
        async with asyncio.timeout(0.05):
            await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)

    assert [e.outcome for e in recorder.events] == [AttemptOutcome.CANCELLED]
    (entry,) = [e for e in logs if e["event"] == "model_usage_record_failed"]
    assert entry["log_level"] == "error"
    assert entry["error_type"] == "RuntimeError"
    assert entry["outcome"] == "cancelled"
    assert PROMPT_TEXT not in repr(logs)
    assert RECORDER_ERROR_TEXT not in repr(logs)


async def test_task_group_sees_only_the_sibling_error_when_recorder_fails_on_cancel(
    server: FakeModelServer, client: httpx.AsyncClient
) -> None:
    server.script(GENERATOR_MODEL, Timeout())
    recorder = FailOnCancelledRecorder()
    request_sent = asyncio.Event()

    async def mark_sent(_: httpx.Request) -> None:
        request_sent.set()

    client.event_hooks["request"] = [mark_sent]
    gateway = make_gateway(client)

    async def failing_sibling() -> None:
        await request_sent.wait()
        msg = "sibling failed"
        raise ValueError(msg)

    async def run_group() -> None:
        async with asyncio.timeout(TEST_DEADLINE_S), asyncio.TaskGroup() as group:
            group.create_task(gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder))
            group.create_task(failing_sibling())

    with pytest.raises(ExceptionGroup) as exc_info:
        await run_group()

    assert [type(e) for e in exc_info.value.exceptions] == [ValueError]
    assert [e.outcome for e in recorder.events] == [AttemptOutcome.CANCELLED]


# --- concurrency slot is released during backoff --------------------------------------


async def test_concurrency_slot_is_released_while_a_call_backs_off(
    server: FakeModelServer, client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    server.script(GENERATOR_MODEL, HttpError(503))
    in_backoff = asyncio.Event()
    release_backoff = asyncio.Event()

    async def gated_sleep(_: float) -> None:
        in_backoff.set()
        await release_backoff.wait()

    gateway = ModelGateway(
        models=default_models(generator=role(GENERATOR_MODEL, max_concurrency=1)),
        retry=NO_JITTER_RETRY,
        client=client,
        sleep=gated_sleep,
    )

    async with asyncio.timeout(TEST_DEADLINE_S), asyncio.TaskGroup() as group:
        call_a = group.create_task(
            gateway.chat(ModelRole.GENERATOR, messages("A"), recorder=recorder)
        )
        await in_backoff.wait()
        result_b = await gateway.chat(ModelRole.GENERATOR, messages("B"), recorder=recorder)
        release_backoff.set()

    assert result_b.content
    assert call_a.result().content
    assert [r.body["messages"][0]["content"] for r in server.requests] == ["A", "B", "A"]
    assert [e.outcome for e in recorder.events] == [
        AttemptOutcome.SERVER_ERROR,
        AttemptOutcome.SUCCEEDED,
        AttemptOutcome.SUCCEEDED,
    ]
