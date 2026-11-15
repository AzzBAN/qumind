"""Gateway ``embed``: batching, order, per-batch metering, concurrency, and shape checks."""

from collections import Counter
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from qumind.core.config import ModelRole
from qumind.core.llm.errors import ModelResponseInvalid, ModelRoleNotConfigured, ModelUnavailable
from qumind.core.usage_types import AttemptOutcome, ModelOperation
from tests.fakes.embedder import FakeEmbedder
from tests.fakes.model_server import FakeModelServer, HttpError
from tests.unit.core.llm.conftest import (
    EMBEDDER_MODEL,
    EMBEDDING_DIMENSIONS,
    NO_JITTER_RETRY,
    RecordingRecorder,
    default_models,
    make_gateway,
    role,
)

TEXTS = (
    "Fotosintesis mengubah cahaya menjadi energi kimia.",
    "Klorofil menyerap cahaya merah dan biru.",
    "Photosynthesis releases oxygen.",
    "Akar menyerap air dari tanah.",
    "Stomata mengatur pertukaran gas.",
    "Glukosa disimpan sebagai pati.",
    "Respirasi sel melepaskan energi.",
)


def mock_client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def embedding_body(vectors: list[tuple[int, list[float]]], **extra: Any) -> dict[str, Any]:
    data = [{"object": "embedding", "index": i, "embedding": v} for i, v in vectors]
    return {"object": "list", "data": data, "usage": {"prompt_tokens": 3}, **extra}


async def test_embed_batches_and_preserves_order(
    server: FakeModelServer, client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    gateway = make_gateway(client, default_models(embedder=role(EMBEDDER_MODEL, batch_size=3)))

    result = await gateway.embed(TEXTS, recorder=recorder)

    expected = FakeEmbedder(EMBEDDING_DIMENSIONS).embed_many(TEXTS)
    assert [list(v) for v in result.vectors] == expected
    assert result.model == EMBEDDER_MODEL
    assert result.dimensions == EMBEDDING_DIMENSIONS
    batches = [r.body["input"] for r in server.requests]
    assert sorted(len(b) for b in batches) == [1, 3, 3]
    assert Counter(t for b in batches for t in b) == Counter(TEXTS)
    assert all(r.path == "/v1/embeddings" for r in server.requests)


async def test_embed_records_one_usage_event_per_batch_attempt(
    server: FakeModelServer, client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    gateway = make_gateway(client, default_models(embedder=role(EMBEDDER_MODEL, batch_size=3)))

    await gateway.embed(TEXTS, recorder=recorder)

    assert len(recorder.events) == 3
    assert len({e.call_id for e in recorder.events}) == 3
    for event in recorder.events:
        assert (event.role, event.model) == (ModelRole.EMBEDDER, EMBEDDER_MODEL)
        assert event.operation is ModelOperation.EMBED
        assert event.outcome is AttemptOutcome.SUCCEEDED
        assert event.input_tokens > 0
        assert event.output_tokens == 0


async def test_embed_orders_vectors_by_response_index(recorder: RecordingRecorder) -> None:
    body = embedding_body([(2, [0.0, 3.0]), (0, [1.0, 0.0]), (1, [0.0, 2.0])])
    async with mock_client(lambda _: httpx.Response(200, json=body)) as client:
        gateway = make_gateway(client)

        result = await gateway.embed(["a", "b", "c"], recorder=recorder)

    assert result.vectors == ((1.0, 0.0), (0.0, 2.0), (0.0, 3.0))


async def test_embed_empty_input_makes_no_request(
    server: FakeModelServer, client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    gateway = make_gateway(client)

    result = await gateway.embed([], recorder=recorder)

    assert result.vectors == ()
    assert result.model == EMBEDDER_MODEL
    assert server.requests == ()
    assert recorder.events == []


async def test_embed_requires_configured_embedder_role(
    client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    models = {k: v for k, v in default_models().items() if k is not ModelRole.EMBEDDER}
    gateway = make_gateway(client, models)

    with pytest.raises(ModelRoleNotConfigured):
        await gateway.embed(["a"], recorder=recorder)


async def test_embed_concurrency_capped_by_embedder_role(recorder: RecordingRecorder) -> None:
    server = FakeModelServer.with_default_models(embedding_dimensions=4, latency_s=0.02)
    models = default_models(embedder=role(EMBEDDER_MODEL, batch_size=1, max_concurrency=2))
    async with server.client(timeout=None) as client:
        gateway = make_gateway(client, models)

        await gateway.embed(TEXTS, recorder=recorder)

    assert server.max_in_flight(EMBEDDER_MODEL) == 2
    assert len(server.requests) == len(TEXTS)


async def test_embed_batch_retries_exhausted_raises_model_unavailable(
    server: FakeModelServer, client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    server.script(EMBEDDER_MODEL, *(HttpError(503) for _ in range(4)))
    models = default_models(embedder=role(EMBEDDER_MODEL, batch_size=1))
    retry = NO_JITTER_RETRY.model_copy(update={"max_attempts": 2})
    gateway = make_gateway(client, models, retry=retry)

    with pytest.raises(ModelUnavailable) as exc_info:
        await gateway.embed(["a", "b"], recorder=recorder)

    assert exc_info.value.data["role"] == "embedder"
    failed = [e for e in recorder.events if e.outcome is AttemptOutcome.SERVER_ERROR]
    assert len(failed) >= 2


@pytest.mark.parametrize(
    "body",
    [
        embedding_body([(0, [1.0, 0.0])]),
        embedding_body([(0, [1.0, 0.0]), (0, [0.0, 1.0])]),
        embedding_body([(0, [1.0, 0.0]), (2, [0.0, 1.0])]),
        embedding_body([(0, [1.0, 0.0]), (1, [0.0, 1.0, 0.0])]),
        embedding_body([(0, [1.0, 0.0]), (1, [])]),
        {"object": "list", "data": [{"index": 0}, {"index": 1}]},
    ],
    ids=["too-few", "duplicate-index", "index-out-of-range", "ragged", "empty-vector", "no-vec"],
)
async def test_embed_rejects_malformed_responses(
    recorder: RecordingRecorder, body: dict[str, Any]
) -> None:
    async with mock_client(lambda _: httpx.Response(200, json=body)) as client:
        gateway = make_gateway(client)

        with pytest.raises(ModelResponseInvalid):
            await gateway.embed(["a", "b"], recorder=recorder)

    assert [e.outcome for e in recorder.events] == [AttemptOutcome.MALFORMED_RESPONSE]


async def test_embed_rejects_dimension_mismatch_across_batches(
    recorder: RecordingRecorder,
) -> None:
    replies = iter([[0.1, 0.2], [0.1, 0.2, 0.3]])

    def respond(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=embedding_body([(0, next(replies))]))

    models = default_models(embedder=role(EMBEDDER_MODEL, batch_size=1, max_concurrency=1))
    async with mock_client(respond) as client:
        gateway = make_gateway(client, models)

        with pytest.raises(ModelResponseInvalid):
            await gateway.embed(["a", "b"], recorder=recorder)
