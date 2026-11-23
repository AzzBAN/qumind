"""Input-token estimates: only on attempts without usable server usage, never on measured ones."""

import asyncio
from dataclasses import dataclass, field

import httpx
import pytest

from qumind.core.config import ModelRole, Settings
from qumind.core.llm.errors import ModelResponseInvalid
from qumind.core.llm.gateway import ModelGateway
from qumind.core.llm.schemas import ChatMessage
from qumind.core.llm.tokens import estimate_tokens
from qumind.core.usage_types import AttemptOutcome
from tests.fakes.model_server import FakeModelServer, HttpError, Timeout
from tests.unit.core.llm.conftest import (
    EMBEDDER_MODEL,
    EMBEDDING_DIMENSIONS,
    GENERATOR_MODEL,
    NO_JITTER_RETRY,
    RecordingRecorder,
    default_models,
    make_gateway,
    role,
)

SYSTEM_TEXT = "Jawab hanya berdasarkan sumber."
USER_TEXT = "Jelaskan fotosintesis secara singkat."
MESSAGES = (
    ChatMessage(role="system", content=SYSTEM_TEXT),
    ChatMessage(role="user", content=USER_TEXT),
)
BATCH = ("Klorofil menyerap cahaya.", "Akar menyerap air.", "Stomata mengatur gas.")


@dataclass
class CountingEstimator:
    """Estimates one token per character and records every text it was asked about."""

    texts: list[str] = field(default_factory=list)

    def __call__(self, text: str) -> int:
        self.texts.append(text)
        return len(text)


def mock_client(body: object) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    )


async def test_failed_chat_attempt_estimates_over_message_contents(
    server: FakeModelServer, client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    server.script(GENERATOR_MODEL, HttpError(503))
    estimator = CountingEstimator()
    gateway = make_gateway(client, token_estimator=estimator)

    await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)

    failed, succeeded = recorder.events
    assert failed.outcome is AttemptOutcome.SERVER_ERROR
    assert (failed.input_tokens, failed.output_tokens, failed.has_server_usage) == (0, 0, False)
    assert failed.estimated_input_tokens == len(SYSTEM_TEXT) + len(USER_TEXT)
    assert succeeded.has_server_usage
    assert succeeded.estimated_input_tokens is None
    assert estimator.texts == [SYSTEM_TEXT, USER_TEXT]


async def test_measured_attempt_never_calls_the_estimator(
    client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    estimator = CountingEstimator()
    gateway = make_gateway(client, token_estimator=estimator)

    await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)
    await gateway.embed(BATCH, recorder=recorder)

    assert all(e.has_server_usage for e in recorder.events)
    assert all(e.estimated_input_tokens is None for e in recorder.events)
    assert estimator.texts == []


async def test_cancelled_attempt_after_send_carries_an_estimate(
    server: FakeModelServer, client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    server.script(GENERATOR_MODEL, Timeout())
    gateway = make_gateway(client, token_estimator=CountingEstimator())

    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.05):
            await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)

    (event,) = recorder.events
    assert event.outcome is AttemptOutcome.CANCELLED
    assert not event.has_server_usage
    assert event.estimated_input_tokens == len(SYSTEM_TEXT) + len(USER_TEXT)


async def test_success_without_server_usage_carries_an_estimate(
    recorder: RecordingRecorder,
) -> None:
    body = {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
    async with mock_client(body) as client:
        gateway = make_gateway(client, token_estimator=CountingEstimator())

        await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)

    (event,) = recorder.events
    assert (event.outcome, event.input_tokens, event.has_server_usage) == (
        AttemptOutcome.SUCCEEDED,
        0,
        False,
    )
    assert event.estimated_input_tokens == len(SYSTEM_TEXT) + len(USER_TEXT)


def embeddings_body(count: int, *, prompt_tokens: int) -> dict[str, object]:
    data = [{"index": i, "embedding": [0.0] * EMBEDDING_DIMENSIONS} for i in range(count)]
    return {"data": data, "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens}}


async def test_zero_prompt_tokens_for_non_empty_embed_input_is_estimated(
    recorder: RecordingRecorder,
) -> None:
    async with mock_client(embeddings_body(len(BATCH), prompt_tokens=0)) as client:
        gateway = make_gateway(client, token_estimator=CountingEstimator())

        await gateway.embed(BATCH, recorder=recorder)

    (event,) = recorder.events
    assert event.outcome is AttemptOutcome.SUCCEEDED
    assert (event.input_tokens, event.output_tokens, event.has_server_usage) == (0, 0, False)
    assert event.estimated_input_tokens == sum(len(t) for t in BATCH)


async def test_zero_prompt_tokens_for_non_empty_chat_input_is_estimated(
    recorder: RecordingRecorder,
) -> None:
    body = {
        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 5},
    }
    async with mock_client(body) as client:
        gateway = make_gateway(client, token_estimator=CountingEstimator())

        await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)

    (event,) = recorder.events
    assert (event.input_tokens, event.output_tokens, event.has_server_usage) == (0, 0, False)
    assert event.estimated_input_tokens == len(SYSTEM_TEXT) + len(USER_TEXT)


async def test_non_zero_prompt_tokens_stay_measured(recorder: RecordingRecorder) -> None:
    estimator = CountingEstimator()
    async with mock_client(embeddings_body(len(BATCH), prompt_tokens=7)) as client:
        gateway = make_gateway(client, token_estimator=estimator)

        await gateway.embed(BATCH, recorder=recorder)

    (event,) = recorder.events
    assert (event.input_tokens, event.has_server_usage) == (7, True)
    assert event.estimated_input_tokens is None
    assert estimator.texts == []


async def test_zero_prompt_tokens_for_empty_input_stay_measured(
    recorder: RecordingRecorder,
) -> None:
    estimator = CountingEstimator()
    async with mock_client(embeddings_body(2, prompt_tokens=0)) as client:
        gateway = make_gateway(client, token_estimator=estimator)

        await gateway.embed(("", ""), recorder=recorder)

    (event,) = recorder.events
    assert (event.input_tokens, event.has_server_usage) == (0, True)
    assert event.estimated_input_tokens is None
    assert estimator.texts == []


@pytest.mark.parametrize(
    ("body", "is_measured"),
    [
        ({"choices": [{"message": {"role": "assistant", "content": None}}]}, False),
        (
            {
                "choices": [{"message": {"role": "assistant", "content": None}}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 0},
            },
            True,
        ),
    ],
    ids=["malformed-without-usage", "malformed-with-usage"],
)
async def test_malformed_attempt_is_estimated_only_without_server_usage(
    recorder: RecordingRecorder, body: object, *, is_measured: bool
) -> None:
    async with mock_client(body) as client:
        gateway = make_gateway(client, token_estimator=CountingEstimator())

        with pytest.raises(ModelResponseInvalid):
            await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)

    (event,) = recorder.events
    assert event.outcome is AttemptOutcome.MALFORMED_RESPONSE
    assert event.has_server_usage is is_measured
    expected = None if is_measured else len(SYSTEM_TEXT) + len(USER_TEXT)
    assert event.estimated_input_tokens == expected


async def test_failed_embed_batch_estimates_over_its_own_texts(
    server: FakeModelServer, client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    server.script(EMBEDDER_MODEL, HttpError(503))
    models = default_models(embedder=role(EMBEDDER_MODEL, batch_size=len(BATCH)))
    gateway = make_gateway(client, models, token_estimator=CountingEstimator())

    await gateway.embed(BATCH, recorder=recorder)

    failed, succeeded = recorder.events
    assert failed.outcome is AttemptOutcome.SERVER_ERROR
    assert failed.estimated_input_tokens == sum(len(t) for t in BATCH)
    assert succeeded.estimated_input_tokens is None


async def test_gateway_uses_the_default_estimator_when_none_is_injected(
    server: FakeModelServer, recorder: RecordingRecorder
) -> None:
    server.script(GENERATOR_MODEL, HttpError(503))
    settings = Settings.model_construct(models=default_models(), model_retry=NO_JITTER_RETRY)

    async with server.client() as client:
        gateway = ModelGateway.from_settings(settings, client)
        await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)

    failed = recorder.events[0]
    assert failed.estimated_input_tokens == estimate_tokens(SYSTEM_TEXT) + estimate_tokens(
        USER_TEXT
    )


async def test_negative_estimate_fails_the_call(
    server: FakeModelServer, client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    server.script(GENERATOR_MODEL, HttpError(503))
    gateway = make_gateway(client, token_estimator=lambda _text: -1)

    with pytest.raises(ValueError, match="non-negative"):
        await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)

    assert recorder.events == []
