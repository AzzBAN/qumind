"""Tracing (off by default), log redaction, and the queue-depth gauge."""

import json
from collections.abc import Iterator

import pytest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import SecretStr

from qumind.core.config import Settings
from qumind.core.observability import (
    REDACTED,
    QueueDepthReporter,
    build_tracer_provider,
    clear_context,
    configure_logging,
    configure_telemetry,
    get_logger,
    redact_sensitive_fields,
    span,
    tracer_provider_in_use,
    use_tracer_provider,
)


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


def test_tracing_disabled_by_default() -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]  # pydantic-settings init kwarg
        database_url=SecretStr("postgresql://x"),
        redis_url=SecretStr("redis://x"),
        api_key_pepper=SecretStr("p"),
        secret_encryption_key=SecretStr("k"),
    )

    assert settings.otlp_endpoint is None
    assert configure_telemetry(endpoint=settings.otlp_endpoint, service_name="q") is False


def test_span_is_a_noop_without_a_provider() -> None:
    with span("job.run", pipeline="p") as active:
        assert not active.is_recording()


def test_build_tracer_provider_names_the_service() -> None:
    provider = build_tracer_provider("http://collector:4318", "qumind-test")

    assert provider.resource.attributes["service.name"] == "qumind-test"


def test_span_records_attributes_and_drops_non_scalars(exporter: InMemorySpanExporter) -> None:
    with span("model.call", role="generator", model="m", content=None):
        pass

    (finished,) = exporter.get_finished_spans()
    assert finished.name == "model.call"
    assert dict(finished.attributes or {}) == {"role": "generator", "model": "m"}


def test_span_records_exception_type_only(exporter: InMemorySpanExporter) -> None:
    with pytest.raises(ValueError, match="private"), span("job.run"):
        raise ValueError("private document text")

    (finished,) = exporter.get_finished_spans()
    assert finished.status.status_code.name == "ERROR"
    assert "private" not in (finished.status.description or "")
    assert all("private" not in str(e.attributes) for e in finished.events)


def test_no_document_text_logged_at_info(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="INFO")
    clear_context()

    get_logger("t").info("indexed", text="SECRET BODY", prompt="P", api_key="K", chunks=3)

    out = capsys.readouterr().out
    line = json.loads(out.strip().splitlines()[-1])
    assert line["chunks"] == 3
    assert "SECRET BODY" not in out
    assert line["api_key"] != "K"
    assert line["text"] == "[redacted]"


def test_sensitive_fields_are_kept_at_debug(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QUMIND_ENV", "development")
    configure_logging(level="DEBUG")

    get_logger("t").debug("dbg", text="visible")

    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["text"] == "visible"
    configure_logging()


def test_production_redacts_sensitive_fields_at_debug_too(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QUMIND_ENV", "production")
    configure_logging(level="DEBUG")

    get_logger("t").debug("dbg", text="private", chunks=2)

    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert (line["text"], line["chunks"]) == (REDACTED, 2)
    configure_logging()


@pytest.mark.parametrize(
    "key",
    ["raw_text", "RAW_TEXT", "Authorization", "X-Api-Key", "x_api_key", "apiKey", "client_secret"],
)
def test_redaction_matches_keys_containing_sensitive_words_case_insensitively(key: str) -> None:
    result = redact_sensitive_fields(None, "info", {key: "value", "event": "e"})

    assert result[key] == REDACTED
    assert result["event"] == "e"


@pytest.mark.parametrize("key", ["input_tokens", "output_tokens", "chunk_count", "duration_ms"])
def test_redaction_keeps_counters_that_merely_resemble_sensitive_words(key: str) -> None:
    assert redact_sensitive_fields(None, "info", {key: 7})[key] == 7


def test_redaction_recurses_into_nested_mappings_and_lists() -> None:
    event = {
        "headers": {"Authorization": "Bearer x", "Accept": "json"},
        "items": [{"body": "doc", "n": 1}, "plain"],
        "n": 3,
    }

    result = redact_sensitive_fields(None, "warning", dict(event))

    assert result["headers"] == {"Authorization": REDACTED, "Accept": "json"}
    assert result["items"] == [{"body": REDACTED, "n": 1}, "plain"]
    assert result["n"] == 3
    assert event["headers"]["Authorization"] == "Bearer x"  # the input is not mutated


def test_log_lines_carry_trace_id_inside_a_span(
    exporter: InMemorySpanExporter, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(level="INFO")

    with span("job.run"):
        get_logger("t").info("inside")

    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert len(line["trace_id"]) == 32


class _Depth:
    def __init__(self, value: int) -> None:
        self.value = value

    async def depth(self) -> int:
        return self.value


async def test_queue_depth_metric_reported() -> None:
    reader = InMemoryMetricReader()
    reporter = QueueDepthReporter(_Depth(7), MeterProvider(metric_readers=[reader]))

    await reporter.report()

    metrics = reader.get_metrics_data()
    assert metrics is not None
    (metric,) = metrics.resource_metrics[0].scope_metrics[0].metrics
    assert metric.name == "qumind.queue.depth"
    assert metric.data.data_points[0].value == 7  # type: ignore[attr-defined]  # union of metric kinds


async def test_queue_depth_failure_is_logged_not_raised() -> None:
    class _Broken:
        async def depth(self) -> int:
            raise OSError("redis down")

    reporter = QueueDepthReporter(_Broken(), MeterProvider())

    await reporter.report()
