"""FastAPI request tracing."""

from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from qumind.api.tracing import instrument_fastapi
from qumind.core.observability import tracer_provider_in_use, use_tracer_provider


@pytest.fixture
def exporter() -> Iterator[InMemorySpanExporter]:
    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    with use_tracer_provider(provider):
        yield memory


@pytest.fixture
def provider(exporter: InMemorySpanExporter) -> TracerProvider:
    active = tracer_provider_in_use()
    assert active is not None
    return active


def test_fastapi_requests_produce_spans(
    exporter: InMemorySpanExporter, provider: TracerProvider
) -> None:
    app = FastAPI()

    @app.get("/ping")
    async def ping() -> dict[str, bool]:
        return {"ok": True}

    instrument_fastapi(app, tracer_provider=provider)
    TestClient(app).get("/ping")

    assert any("/ping" in s.name for s in exporter.get_finished_spans())
