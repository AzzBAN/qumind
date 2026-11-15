"""Model gateway chat path: role resolution, concurrency caps, retries, errors, and metering."""

import asyncio
import json
import traceback
from collections.abc import Callable

import httpx
import pytest
from structlog.testing import capture_logs

from qumind.core.config import ModelRetrySettings, ModelRole, Settings
from qumind.core.llm.errors import (
    ModelRequestRejected,
    ModelResponseInvalid,
    ModelRoleNotConfigured,
    ModelUnavailable,
)
from qumind.core.llm.gateway import ModelGateway
from qumind.core.llm.schemas import ChatMessage, JsonSchemaFormat, ResponseFormat
from qumind.core.usage_types import AttemptOutcome, ModelOperation
from tests.fakes.model_server import (
    FakeModelServer,
    HttpError,
    MalformedBody,
    Timeout,
)
from tests.unit.core.llm.conftest import (
    GENERATOR_MODEL,
    NO_JITTER_RETRY,
    VERIFIER_MODEL,
    RecordingRecorder,
    RecordingSleep,
    TickingClock,
    default_models,
    make_gateway,
    role,
)

PROMPT_TEXT = "Jelaskan fotosintesis secara singkat."
SERVER_ERROR_TEXT = "secret upstream detail"
MESSAGES = (ChatMessage(role="user", content=PROMPT_TEXT),)


def mock_client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_role_resolves_url_and_model_from_config(
    server: FakeModelServer, recorder: RecordingRecorder
) -> None:
    seen: list[httpx.Request] = []

    async def capture(request: httpx.Request) -> None:
        seen.append(request)

    models = default_models(
        generator=role(GENERATOR_MODEL, base_url="http://gen.local/v1", timeout_s=7.5),
        verifier=role(VERIFIER_MODEL, base_url="http://verify.local:9000/v1/", timeout_s=3.0),
    )
    async with server.client(timeout=None) as client:
        client.event_hooks["request"] = [capture]
        gateway = make_gateway(client, models)

        generated = await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)
        verified = await gateway.chat(ModelRole.VERIFIER, MESSAGES, recorder=recorder)

    assert [str(r.url) for r in seen] == [
        "http://gen.local/v1/chat/completions",
        "http://verify.local:9000/v1/chat/completions",
    ]
    assert [r.extensions["timeout"]["read"] for r in seen] == [7.5, 3.0]
    assert [r.model for r in server.requests] == [GENERATOR_MODEL, VERIFIER_MODEL]
    assert (generated.model, verified.model) == (GENERATOR_MODEL, VERIFIER_MODEL)
    assert gateway.role_settings(ModelRole.VERIFIER).base_url == "http://verify.local:9000/v1/"


async def test_unconfigured_role_raises_without_calling_server(
    server: FakeModelServer, client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    gateway = make_gateway(client, default_models())

    with pytest.raises(ModelRoleNotConfigured) as exc_info:
        await gateway.chat(ModelRole.TOPIC_EXTRACTOR, MESSAGES, recorder=recorder)

    assert exc_info.value.code == "model_role_not_configured"
    assert exc_info.value.data == {"role": "topic_extractor"}
    assert server.requests == ()
    assert recorder.events == []


@pytest.mark.parametrize("non_chat_role", [ModelRole.EMBEDDER, ModelRole.RERANKER])
async def test_chat_rejects_non_chat_roles(
    client: httpx.AsyncClient, recorder: RecordingRecorder, non_chat_role: ModelRole
) -> None:
    gateway = make_gateway(client)

    with pytest.raises(ValueError, match="not a chat role"):
        await gateway.chat(non_chat_role, MESSAGES, recorder=recorder)


async def test_chat_sends_messages_response_format_and_only_set_params(
    server: FakeModelServer, client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    response_format = ResponseFormat(
        type="json_schema", json_schema=JsonSchemaFormat(name="reply", schema=schema)
    )
    gateway = make_gateway(client)

    result = await gateway.chat(
        ModelRole.GENERATOR,
        MESSAGES,
        recorder=recorder,
        response_format=response_format,
        max_tokens=256,
    )

    body = server.requests[0].body
    assert body["model"] == GENERATOR_MODEL
    assert body["messages"] == [{"role": "user", "content": PROMPT_TEXT}]
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "reply", "schema": schema, "strict": True},
    }
    assert body["max_tokens"] == 256
    assert "temperature" not in body
    assert "seed" not in body
    assert set(json.loads(result.content)) == {"answer"}
    assert result.finish_reason == "stop"


async def test_concurrency_capped_per_role(recorder: RecordingRecorder) -> None:
    server = FakeModelServer.with_default_models(latency_s=0.02)
    models = default_models(
        generator=role(GENERATOR_MODEL, max_concurrency=2),
        verifier=role(VERIFIER_MODEL, max_concurrency=3),
    )
    async with server.client(timeout=None) as client:
        gateway = make_gateway(client, models)
        calls = [
            gateway.chat(r, MESSAGES, recorder=recorder)
            for r in (ModelRole.GENERATOR, ModelRole.VERIFIER)
            for _ in range(8)
        ]

        await asyncio.gather(*calls)

    assert server.max_in_flight(GENERATOR_MODEL) == 2
    assert server.max_in_flight(VERIFIER_MODEL) == 3
    assert len(recorder.events) == 16


async def test_transient_errors_retried_then_model_unavailable(
    server: FakeModelServer,
    client: httpx.AsyncClient,
    recorder: RecordingRecorder,
    sleep: RecordingSleep,
) -> None:
    server.script(
        GENERATOR_MODEL,
        HttpError(503, SERVER_ERROR_TEXT),
        HttpError(429, SERVER_ERROR_TEXT),
        HttpError(500, SERVER_ERROR_TEXT),
    )
    gateway = make_gateway(client, sleep=sleep)

    with pytest.raises(ModelUnavailable) as exc_info:
        await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)

    error = exc_info.value
    assert error.code == "model_unavailable"
    assert error.data == {"role": "generator", "attempts": 3}
    assert SERVER_ERROR_TEXT not in error.message
    assert len(server.requests) == 3
    assert sleep.calls == [1.0, 2.0]
    assert [e.outcome for e in recorder.events] == [
        AttemptOutcome.SERVER_ERROR,
        AttemptOutcome.RATE_LIMITED,
        AttemptOutcome.SERVER_ERROR,
    ]
    assert [e.status_code for e in recorder.events] == [503, 429, 500]


async def test_transient_error_then_success_returns_completion(
    server: FakeModelServer,
    client: httpx.AsyncClient,
    recorder: RecordingRecorder,
    sleep: RecordingSleep,
) -> None:
    server.script(GENERATOR_MODEL, HttpError(502), "pulih")
    gateway = make_gateway(client, sleep=sleep)

    result = await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)

    assert result.content == "pulih"
    assert len(server.requests) == 2
    assert sleep.calls == [1.0]


async def test_backoff_is_exponential_and_capped(
    server: FakeModelServer,
    client: httpx.AsyncClient,
    recorder: RecordingRecorder,
    sleep: RecordingSleep,
) -> None:
    server.script(GENERATOR_MODEL, *(HttpError(503) for _ in range(4)))
    retry = ModelRetrySettings(
        max_attempts=5, backoff_multiplier_s=1.0, backoff_max_s=3.0, backoff_jitter_s=0.0
    )
    gateway = make_gateway(client, retry=retry, sleep=sleep)

    await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)

    assert sleep.calls == [1.0, 2.0, 3.0, 3.0]


async def test_rate_limit_honours_retry_after_up_to_backoff_cap(
    server: FakeModelServer,
    client: httpx.AsyncClient,
    recorder: RecordingRecorder,
    sleep: RecordingSleep,
) -> None:
    server.script(
        GENERATOR_MODEL,
        HttpError(429, retry_after_s=5),
        HttpError(429, retry_after_s=600),
    )
    gateway = make_gateway(client, sleep=sleep)

    await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)

    assert sleep.calls == [5.0, NO_JITTER_RETRY.backoff_max_s]


async def test_usage_recorded_for_every_call_including_failed_attempts(
    server: FakeModelServer, client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    server.script(GENERATOR_MODEL, HttpError(503))
    gateway = make_gateway(client, clock=TickingClock(step_s=0.25))

    result = await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)
    await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)

    failed, succeeded, second_call = recorder.events
    assert failed.call_id == succeeded.call_id != second_call.call_id
    assert (failed.attempt, succeeded.attempt, second_call.attempt) == (1, 2, 1)
    for event in recorder.events:
        assert (event.role, event.model) == (ModelRole.GENERATOR, GENERATOR_MODEL)
        assert event.operation is ModelOperation.CHAT
        assert event.duration_ms == 250
    assert (failed.outcome, failed.is_success, failed.status_code) == (
        AttemptOutcome.SERVER_ERROR,
        False,
        503,
    )
    assert (failed.input_tokens, failed.output_tokens, failed.has_server_usage) == (0, 0, False)
    assert (succeeded.outcome, succeeded.is_success, succeeded.status_code) == (
        AttemptOutcome.SUCCEEDED,
        True,
        200,
    )
    assert succeeded.has_server_usage
    assert succeeded.input_tokens == result.input_tokens > 0
    assert succeeded.output_tokens == result.output_tokens > 0


@pytest.mark.parametrize("status_code", [400, 401, 404, 413, 422])
async def test_client_errors_are_not_retried(
    server: FakeModelServer,
    client: httpx.AsyncClient,
    recorder: RecordingRecorder,
    sleep: RecordingSleep,
    status_code: int,
) -> None:
    server.script(GENERATOR_MODEL, HttpError(status_code, SERVER_ERROR_TEXT))
    gateway = make_gateway(client, sleep=sleep)

    with pytest.raises(ModelRequestRejected) as exc_info:
        await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)

    assert exc_info.value.code == "model_request_rejected"
    assert exc_info.value.status_code == status_code
    assert SERVER_ERROR_TEXT not in exc_info.value.message
    assert len(server.requests) == 1
    assert sleep.calls == []
    assert [(e.outcome, e.status_code) for e in recorder.events] == [
        (AttemptOutcome.REJECTED, status_code)
    ]


async def test_timeout_is_retried_then_model_unavailable(
    server: FakeModelServer, client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    server.script(GENERATOR_MODEL, Timeout(), Timeout())
    models = default_models(generator=role(GENERATOR_MODEL, timeout_s=0.05))
    retry = NO_JITTER_RETRY.model_copy(update={"max_attempts": 2})
    gateway = make_gateway(client, models, retry=retry)

    with pytest.raises(ModelUnavailable):
        await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)

    assert [(e.outcome, e.status_code) for e in recorder.events] == [
        (AttemptOutcome.TIMEOUT, None),
        (AttemptOutcome.TIMEOUT, None),
    ]
    assert server.in_flight(GENERATOR_MODEL) == 0


async def test_connection_error_is_retried_as_transport_error(
    recorder: RecordingRecorder,
) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    async with mock_client(refuse) as client:
        gateway = make_gateway(client)

        with pytest.raises(ModelUnavailable):
            await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)

    assert [e.outcome for e in recorder.events] == [AttemptOutcome.TRANSPORT_ERROR] * 3


async def test_malformed_body_raises_typed_error_without_retry(
    server: FakeModelServer,
    client: httpx.AsyncClient,
    recorder: RecordingRecorder,
    sleep: RecordingSleep,
) -> None:
    server.script(GENERATOR_MODEL, MalformedBody())
    gateway = make_gateway(client, sleep=sleep)

    with pytest.raises(ModelResponseInvalid) as exc_info:
        await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)

    assert exc_info.value.code == "model_response_invalid"
    assert "<truncated" not in "".join(traceback.format_exception(exc_info.value))
    assert len(server.requests) == 1
    assert sleep.calls == []
    assert [(e.outcome, e.status_code) for e in recorder.events] == [
        (AttemptOutcome.MALFORMED_RESPONSE, 200)
    ]


@pytest.mark.parametrize(
    "body",
    [
        {"choices": []},
        {"choices": [{"message": {"role": "assistant", "content": None}}]},
        {"object": "list", "data": []},
        ["not", "an", "object"],
        {"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": -1}},
    ],
    ids=["no-choices", "null-content", "wrong-shape", "array", "negative-usage"],
)
async def test_response_shape_violations_raise_model_response_invalid(
    recorder: RecordingRecorder, body: object
) -> None:
    async with mock_client(lambda _: httpx.Response(200, json=body)) as client:
        gateway = make_gateway(client)

        with pytest.raises(ModelResponseInvalid):
            await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)

    assert [e.outcome for e in recorder.events] == [AttemptOutcome.MALFORMED_RESPONSE]


async def test_missing_server_usage_records_zero_tokens_and_flags_it(
    recorder: RecordingRecorder,
) -> None:
    body = {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
    async with mock_client(lambda _: httpx.Response(200, json=body)) as client:
        gateway = make_gateway(client)

        result = await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)

    assert (result.content, result.input_tokens, result.output_tokens) == ("ok", 0, 0)
    (event,) = recorder.events
    assert event.is_success
    assert not event.has_server_usage


async def test_cancelled_call_records_cancelled_attempt(
    server: FakeModelServer, client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    server.script(GENERATOR_MODEL, Timeout())
    gateway = make_gateway(client)

    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.05):
            await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)

    assert [e.outcome for e in recorder.events] == [AttemptOutcome.CANCELLED]
    assert server.in_flight(GENERATOR_MODEL) == 0


async def test_recorder_failure_propagates_and_is_not_retried(
    server: FakeModelServer, client: httpx.AsyncClient
) -> None:
    class BrokenRecorder:
        calls = 0

        async def record(self, usage: object) -> None:
            BrokenRecorder.calls += 1
            msg = "ledger unavailable"
            raise RuntimeError(msg)

    gateway = make_gateway(client)

    with pytest.raises(RuntimeError, match="ledger unavailable"):
        await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=BrokenRecorder())

    assert BrokenRecorder.calls == 1
    assert len(server.requests) == 1


async def test_failed_attempt_logs_omit_prompt_and_server_body(
    server: FakeModelServer, client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    server.script(GENERATOR_MODEL, HttpError(503, SERVER_ERROR_TEXT))
    gateway = make_gateway(client)

    with capture_logs() as logs:
        await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)

    (entry,) = [e for e in logs if e["event"] == "model_attempt_failed"]
    assert entry["log_level"] == "warning"
    assert entry["outcome"] == "server_error"
    assert entry["role"] == "generator"
    rendered = repr(logs)
    assert PROMPT_TEXT not in rendered
    assert SERVER_ERROR_TEXT not in rendered


async def test_gateway_from_settings_uses_configured_roles_and_retry(
    server: FakeModelServer,
) -> None:
    settings = Settings.model_construct(
        models=default_models(), model_retry=NO_JITTER_RETRY.model_copy()
    )

    async with server.client() as client:
        gateway = ModelGateway.from_settings(settings, client)

    assert gateway.role_settings(ModelRole.EMBEDDER).model == "fake-embedder"
    assert gateway.retry_settings == NO_JITTER_RETRY


async def test_call_cancelled_while_queued_for_a_slot_is_not_metered(
    server: FakeModelServer, client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    server.script(GENERATOR_MODEL, Timeout())
    gateway = make_gateway(
        client, default_models(generator=role(GENERATOR_MODEL, max_concurrency=1))
    )
    calls = [gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder) for _ in range(2)]

    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.05):
            await asyncio.gather(*calls)

    assert len(server.requests) == 1
    assert [e.outcome for e in recorder.events] == [AttemptOutcome.CANCELLED]
