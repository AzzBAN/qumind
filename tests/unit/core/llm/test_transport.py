"""Transport-level classification of HTTP replies, and gateway input schemas."""

import httpx
import pytest
from pydantic import ValidationError

from qumind.core.config import ModelRole
from qumind.core.llm.errors import ModelUnavailable
from qumind.core.llm.schemas import ChatMessage, JsonSchemaFormat, ResponseFormat
from qumind.core.llm.transport import MIN_POOL_CONNECTIONS, build_http_client, pool_limits
from qumind.core.usage_types import AttemptOutcome
from tests.unit.core.llm.conftest import (
    NO_JITTER_RETRY,
    RecordingRecorder,
    RecordingSleep,
    default_models,
    make_gateway,
    role,
)

MESSAGES = (ChatMessage(role="user", content="Halo"),)


async def test_request_timeout_status_is_retried_as_timeout(
    recorder: RecordingRecorder,
) -> None:
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(408))
    ) as client:
        gateway = make_gateway(client)

        with pytest.raises(ModelUnavailable):
            await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)

    assert [(e.outcome, e.status_code) for e in recorder.events] == [
        (AttemptOutcome.TIMEOUT, 408)
    ] * NO_JITTER_RETRY.max_attempts


@pytest.mark.parametrize(
    "retry_after", ["Wed, 21 Oct 2026 07:28:00 GMT", "-1", "nan"], ids=["date", "neg", "nan"]
)
async def test_unusable_retry_after_falls_back_to_backoff(
    recorder: RecordingRecorder, retry_after: str
) -> None:
    sleep = RecordingSleep()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(429, headers={"Retry-After": retry_after})
        )
    ) as client:
        gateway = make_gateway(client, sleep=sleep)

        with pytest.raises(ModelUnavailable):
            await gateway.chat(ModelRole.GENERATOR, MESSAGES, recorder=recorder)

    assert sleep.calls == [1.0, 2.0]


async def test_build_http_client_does_not_follow_redirects() -> None:
    async with build_http_client(default_models()) as client:
        assert isinstance(client, httpx.AsyncClient)
        assert client.follow_redirects is False


def test_pool_limits_sum_max_concurrency_across_configured_roles() -> None:
    models = {
        ModelRole.GENERATOR: role("g", max_concurrency=6),
        ModelRole.VERIFIER: role("v", max_concurrency=10),
        ModelRole.EMBEDDER: role("e", max_concurrency=20),
    }

    limits = pool_limits(models)

    assert limits.max_connections == 36
    assert limits.max_keepalive_connections == 36


@pytest.mark.parametrize("concurrency", [None, 1], ids=["no-roles", "tiny-role"])
def test_pool_limits_keep_a_minimum_pool(concurrency: int | None) -> None:
    models = {} if concurrency is None else {ModelRole.GENERATOR: role("g", max_concurrency=1)}

    limits = pool_limits(models)

    assert limits.max_connections == MIN_POOL_CONNECTIONS
    assert limits.max_keepalive_connections == MIN_POOL_CONNECTIONS


@pytest.mark.parametrize(
    "kwargs",
    [
        {"type": "json_schema"},
        {"type": "json_object", "json_schema": JsonSchemaFormat(name="x", schema={})},
    ],
    ids=["schema-missing", "schema-unexpected"],
)
def test_response_format_requires_schema_only_for_json_schema(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ResponseFormat.model_validate(kwargs)
