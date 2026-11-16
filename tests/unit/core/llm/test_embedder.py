"""Embedder role wrapper: dimension check (plan B3), metering, and the startup probe."""

import httpx
import pytest

from qumind.core.config import ModelRole
from qumind.core.llm.embedder import DimensionSource, Embedder
from qumind.core.llm.errors import EmbeddingDimensionMismatch, ModelRoleNotConfigured
from qumind.core.usage_types import AttemptOutcome, ModelOperation
from tests.fakes.model_server import FakeModelServer
from tests.unit.core.llm.conftest import (
    EMBEDDER_MODEL,
    EMBEDDING_DIMENSIONS,
    RecordingRecorder,
    default_models,
    make_gateway,
    role,
)

TEXTS = (
    "Fotosintesis mengubah cahaya menjadi energi kimia.",
    "Klorofil menyerap cahaya merah dan biru.",
    "Photosynthesis releases oxygen.",
)
WRONG_DIMENSIONS = EMBEDDING_DIMENSIONS * 2


def make_embedder(client: httpx.AsyncClient, *, dimensions: int, **embedder: object) -> Embedder:
    models = default_models(embedder=role(EMBEDDER_MODEL, **embedder))
    return Embedder(make_gateway(client, models), dimensions=dimensions)


async def test_dimension_mismatch_fails_fast(
    client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    embedder = make_embedder(client, dimensions=WRONG_DIMENSIONS)

    with pytest.raises(EmbeddingDimensionMismatch) as caught:
        await embedder.embed(TEXTS, recorder=recorder)

    assert caught.value.data == {
        "role": ModelRole.EMBEDDER.value,
        "expected": WRONG_DIMENSIONS,
        "actual": EMBEDDING_DIMENSIONS,
        "source": DimensionSource.MODEL.value,
    }
    assert caught.value.code == "embedding_dimension_mismatch"
    assert EMBEDDER_MODEL not in caught.value.message


async def test_embed_returns_vectors_and_configured_model_when_dimensions_match(
    client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    embedder = make_embedder(client, dimensions=EMBEDDING_DIMENSIONS)

    result = await embedder.embed(TEXTS, recorder=recorder)

    assert len(result.vectors) == len(TEXTS)
    assert result.dimensions == EMBEDDING_DIMENSIONS
    assert result.model == embedder.model == EMBEDDER_MODEL
    assert embedder.dimensions == EMBEDDING_DIMENSIONS


async def test_embed_meters_every_batch_through_the_recorder(
    client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    embedder = make_embedder(client, dimensions=EMBEDDING_DIMENSIONS, batch_size=2)

    await embedder.embed(TEXTS, recorder=recorder)

    assert len(recorder.events) == 2
    assert all(e.role is ModelRole.EMBEDDER for e in recorder.events)
    assert all(e.operation is ModelOperation.EMBED for e in recorder.events)
    assert all(e.outcome is AttemptOutcome.SUCCEEDED for e in recorder.events)


async def test_mismatched_call_is_still_metered(
    client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    embedder = make_embedder(client, dimensions=WRONG_DIMENSIONS)

    with pytest.raises(EmbeddingDimensionMismatch):
        await embedder.embed(TEXTS, recorder=recorder)

    assert [e.outcome for e in recorder.events] == [AttemptOutcome.SUCCEEDED]


async def test_embed_respects_role_concurrency_cap(
    server: FakeModelServer, client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    embedder = make_embedder(
        client, dimensions=EMBEDDING_DIMENSIONS, batch_size=1, max_concurrency=1
    )

    await embedder.embed(TEXTS, recorder=recorder)

    assert len(server.requests) == len(TEXTS)
    assert server.max_in_flight(EMBEDDER_MODEL) == 1


async def test_embed_of_no_texts_makes_no_call(
    server: FakeModelServer, client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    embedder = make_embedder(client, dimensions=EMBEDDING_DIMENSIONS)

    result = await embedder.embed((), recorder=recorder)

    assert result.vectors == ()
    assert server.requests == ()
    assert recorder.events == []


async def test_startup_check_probes_the_model_once_when_all_dimensions_match(
    server: FakeModelServer, client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    embedder = make_embedder(client, dimensions=EMBEDDING_DIMENSIONS)

    await embedder.verify_dimensions(column_dimensions=EMBEDDING_DIMENSIONS, recorder=recorder)

    assert len(server.requests) == 1
    assert [e.operation for e in recorder.events] == [ModelOperation.EMBED]


async def test_startup_check_rejects_column_mismatch_before_calling_the_model(
    server: FakeModelServer, client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    embedder = make_embedder(client, dimensions=EMBEDDING_DIMENSIONS)

    with pytest.raises(EmbeddingDimensionMismatch) as caught:
        await embedder.verify_dimensions(column_dimensions=WRONG_DIMENSIONS, recorder=recorder)

    assert caught.value.data["source"] == DimensionSource.DATABASE.value
    assert caught.value.data["expected"] == EMBEDDING_DIMENSIONS
    assert caught.value.data["actual"] == WRONG_DIMENSIONS
    assert server.requests == ()


async def test_startup_check_rejects_missing_column(
    server: FakeModelServer, client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    embedder = make_embedder(client, dimensions=EMBEDDING_DIMENSIONS)

    with pytest.raises(EmbeddingDimensionMismatch) as caught:
        await embedder.verify_dimensions(column_dimensions=None, recorder=recorder)

    assert caught.value.data["actual"] is None
    assert server.requests == ()


async def test_startup_check_rejects_model_output_mismatch(
    client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    embedder = make_embedder(client, dimensions=WRONG_DIMENSIONS)

    with pytest.raises(EmbeddingDimensionMismatch) as caught:
        await embedder.verify_dimensions(column_dimensions=WRONG_DIMENSIONS, recorder=recorder)

    assert caught.value.data["source"] == DimensionSource.MODEL.value


async def test_embedder_requires_a_configured_embedder_role(client: httpx.AsyncClient) -> None:
    models = {ModelRole.GENERATOR: role("fake-generator")}

    with pytest.raises(ModelRoleNotConfigured):
        Embedder(make_gateway(client, models), dimensions=EMBEDDING_DIMENSIONS)


async def test_embedder_rejects_non_positive_dimensions(client: httpx.AsyncClient) -> None:
    with pytest.raises(ValueError, match="dimensions"):
        Embedder(make_gateway(client), dimensions=0)
