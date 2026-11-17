"""Tracing never exports document text, prompt content, SQL parameters, or URL query strings.

Spans from the SQLAlchemy and httpx instrumentors are collected in memory while documents are
indexed through the fake model server; every span's name, attributes, events, and status are
searched for the markers planted in the documents and in a request URL.
"""

from collections.abc import Iterator

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from qumind.core.observability import instrument_httpx, instrument_sqlalchemy
from tests.fakes.model_server import DEFAULT_BASE_URL
from tests.integration.api.conftest import seed_app  # noqa: F401  # fixture used by rig
from tests.integration.e2e_rig import COLLECTION_URL, NS_URL, Rig, rig  # noqa: F401  # fixture

pytestmark = pytest.mark.integration

DOC_MARKER = "ZEBRAMARKER7731"
QUERY_MARKER = "QUERYSECRET9912"
PROMPT_FRAGMENTS = ("untrusted", "<source", "Fotosintesis")


@pytest.fixture
def exporter() -> Iterator[InMemorySpanExporter]:
    memory = InMemorySpanExporter()
    yield memory
    memory.clear()


def _everything(span: ReadableSpan) -> str:
    parts = [span.name, str(dict(span.attributes or {})), str(span.status.description)]
    parts += [f"{event.name} {dict(event.attributes or {})}" for event in span.events]
    return " ".join(parts)


async def _index_documents(rig: Rig) -> None:  # noqa: F811
    h = rig.app.headers
    await rig.api.put(NS_URL, headers=h)
    await rig.api.put(COLLECTION_URL, json={}, headers=h)
    content = f"# Fotosintesis\n\nTumbuhan mengubah cahaya menjadi energi. {DOC_MARKER}\n"
    response = await rig.api.put(
        f"{COLLECTION_URL}/documents/doc", json={"content": content, "title": DOC_MARKER}, headers=h
    )
    assert response.status_code == 200
    await rig.run_worker()


async def test_no_document_text_prompt_or_query_string_in_any_span(
    rig: Rig,  # noqa: F811
    exporter: InMemorySpanExporter,
) -> None:
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    instrument_sqlalchemy(rig.db.engine, tracer_provider=provider)
    instrument_httpx(rig.model_client, tracer_provider=provider)

    await _index_documents(rig)
    await rig.model_client.get(f"{DEFAULT_BASE_URL}/models?sig={QUERY_MARKER}")

    spans = exporter.get_finished_spans()
    kinds = {str(s.attributes.get("db.system")) for s in spans if s.attributes}
    assert "postgresql" in kinds  # database spans were really collected
    assert any(s.name == "POST" or "http.url" in (s.attributes or {}) for s in spans)
    blob = "\n".join(_everything(span) for span in spans)
    assert DOC_MARKER not in blob
    assert QUERY_MARKER not in blob
    assert not [fragment for fragment in PROMPT_FRAGMENTS if fragment in blob]
