"""structlog JSON logging with bound correlation ids, plus optional OpenTelemetry.

Tracing and metrics are off unless ``QUMIND_OTLP_ENDPOINT`` is set. ``span`` is always safe to
call: without a configured provider it is a no-op. Span attributes carry ids, roles, and sizes,
never document text, prompts, or model output.
"""

import logging
import os
import re
from collections.abc import Iterator, Mapping, MutableMapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Protocol, TextIO

import httpx
import structlog
from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Span, Status, StatusCode
from sqlalchemy.ext.asyncio import AsyncEngine
from structlog.contextvars import bind_contextvars, clear_contextvars, unbind_contextvars
from structlog.stdlib import BoundLogger

REDACTED = "[redacted]"
# Words that mark a field as holding document text, prompts, model output, or credentials. A key
# is split into words (case, ``-``, ``_``, and camelCase boundaries), so ``raw_text`` and
# ``X-Api-Key`` match while counters such as ``input_tokens`` do not.
_SENSITIVE_WORDS = frozenset(
    {
        "text",
        "texts",
        "content",
        "contents",
        "prompt",
        "prompts",
        "messages",
        "completion",
        "completions",
        "body",
        "secret",
        "secrets",
        "password",
        "passwd",
        "authorization",
        "token",
        "cookie",
        "credential",
        "credentials",
    }
)
_SENSITIVE_PHRASES = ("api_key", "apikey")
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_PRODUCTION_ENV = "production"
_TRACE_ID_HEX_WIDTH = 32
_SPAN_ID_HEX_WIDTH = 16
_TRACER_NAME = "qumind"
_provider_override: ContextVar[TracerProvider | None] = ContextVar(
    "qumind_tracer_provider", default=None
)

_log_state = structlog.get_logger(__name__)


def _is_sensitive_key(key: str) -> bool:
    normalized = _NON_ALNUM.sub("_", _CAMEL_BOUNDARY.sub("_", key).lower()).strip("_")
    if any(phrase in normalized for phrase in _SENSITIVE_PHRASES):
        return True
    return not _SENSITIVE_WORDS.isdisjoint(normalized.split("_"))


def _redact_value(value: object) -> object:
    """Copy ``value`` with sensitive entries of nested mappings and lists replaced."""
    if isinstance(value, Mapping):
        return {
            key: REDACTED
            if isinstance(key, str) and _is_sensitive_key(key)
            else _redact_value(item)
            for key, item in value.items()
        }
    if isinstance(value, list | tuple):
        return [_redact_value(item) for item in value]
    return value


def _is_production() -> bool:
    return os.environ.get("QUMIND_ENV", "").strip().lower() == _PRODUCTION_ENV


def redact_sensitive_fields(
    _logger: object, method_name: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    """Replace sensitive values with a marker, at any depth.

    Debug lines pass through unredacted outside production only; production always redacts.
    """
    if method_name == "debug" and not _is_production():
        return event_dict
    for key in list(event_dict):
        if _is_sensitive_key(key):
            event_dict[key] = REDACTED
        else:
            event_dict[key] = _redact_value(event_dict[key])
    return event_dict


def add_trace_ids(
    _logger: object, _method_name: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    """Add ``trace_id`` / ``span_id`` when a recording span is active."""
    context = trace.get_current_span().get_span_context()
    if context.is_valid:
        event_dict["trace_id"] = format(context.trace_id, f"0{_TRACE_ID_HEX_WIDTH}x")
        event_dict["span_id"] = format(context.span_id, f"0{_SPAN_ID_HEX_WIDTH}x")
    return event_dict


def configure_logging(level: str = "INFO", *, stream: TextIO | None = None) -> None:
    """Configure structlog to emit one JSON object per line (stdout unless ``stream`` is given)."""
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            add_trace_ids,
            redact_sensitive_fields,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelName(level.upper())),
        logger_factory=structlog.PrintLoggerFactory(file=stream),
        cache_logger_on_first_use=False,
    )


def bind_context(
    *, request_id: str | None = None, job_id: str | None = None, namespace_id: str | None = None
) -> None:
    """Bind correlation ids to the current context; ``None`` values are ignored."""
    values = {
        "request_id": request_id,
        "job_id": job_id,
        "namespace_id": namespace_id,
    }
    bind_contextvars(**{k: v for k, v in values.items() if v is not None})


def unbind_context(*keys: str) -> None:
    unbind_contextvars(*keys)


def clear_context() -> None:
    clear_contextvars()


def get_logger(name: str | None = None) -> BoundLogger:
    logger: BoundLogger = structlog.get_logger(name)
    return logger


# -- tracing -----------------------------------------------------------------------------


def build_tracer_provider(endpoint: str, service_name: str) -> TracerProvider:
    """A provider that batches spans to the OTLP/HTTP collector at ``endpoint``."""
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(
        BatchSpanProcessor(OTLPSpanExporter(endpoint=_signal_url(endpoint, "traces")))
    )
    return provider


def _signal_url(endpoint: str, signal: str) -> str:
    return f"{endpoint.rstrip('/')}/v1/{signal}"


def configure_telemetry(*, endpoint: str | None, service_name: str) -> bool:
    """Install global OTLP tracing and metrics. Returns ``False`` (and does nothing) when
    ``endpoint`` is unset."""
    if not endpoint:
        return False
    from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
    from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

    trace.set_tracer_provider(build_tracer_provider(endpoint, service_name))
    reader = PeriodicExportingMetricReader(
        OTLPMetricExporter(endpoint=_signal_url(endpoint, "metrics"))
    )
    metrics.set_meter_provider(
        MeterProvider(
            metric_readers=[reader], resource=Resource.create({"service.name": service_name})
        )
    )
    _log_state.info("telemetry_enabled", service_name=service_name)
    return True


@contextmanager
def use_tracer_provider(provider: TracerProvider) -> Iterator[None]:
    """Route ``span`` to ``provider`` in this context (tests; avoids the set-once global)."""
    token = _provider_override.set(provider)
    try:
        yield
    finally:
        _provider_override.reset(token)


def tracer_provider_in_use() -> TracerProvider | None:
    return _provider_override.get()


@contextmanager
def span(name: str, **attributes: object) -> Iterator[Span]:
    """Open a span; scalar ``attributes`` are recorded, others are skipped.

    On error the span records only the exception type, never its message.
    """
    override = _provider_override.get()
    tracer = (override or trace.get_tracer_provider()).get_tracer(_TRACER_NAME)
    with tracer.start_as_current_span(
        name, record_exception=False, set_status_on_exception=False
    ) as active:
        for key, value in attributes.items():
            if isinstance(value, str | bool | int | float):
                active.set_attribute(key, value)
        try:
            yield active
        except BaseException as error:
            active.set_status(Status(StatusCode.ERROR, type(error).__name__))
            active.set_attribute("error.type", type(error).__name__)
            raise


def _strip_url_query(span: Span, request: Any) -> None:  # noqa: ANN401  # httpx RequestInfo
    """Overwrite the span's URL attributes with scheme, host, and path only.

    Request URLs can carry credentials or signed-URL tokens in the query string (file fetches
    use client-supplied URLs), and those must not reach the trace backend.
    """
    url = request.url
    if not isinstance(url, httpx.URL):
        return
    clean = str(url.copy_with(query=None, fragment=None, username=None, password=None))
    span.set_attribute("http.url", clean)
    span.set_attribute("url.full", clean)


async def _astrip_url_query(span: Span, request: Any) -> None:  # noqa: ANN401
    _strip_url_query(span, request)


def instrument_httpx(
    client: httpx.AsyncClient | None = None, *, tracer_provider: TracerProvider | None = None
) -> None:
    """Trace outgoing httpx calls (every client, or just ``client``), without URL queries."""
    from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

    if client is not None:
        HTTPXClientInstrumentor.instrument_client(
            client, tracer_provider=tracer_provider, request_hook=_astrip_url_query
        )
        return
    HTTPXClientInstrumentor().instrument(
        tracer_provider=tracer_provider,
        request_hook=_strip_url_query,
        async_request_hook=_astrip_url_query,
    )


def instrument_sqlalchemy(
    engine: AsyncEngine, *, tracer_provider: TracerProvider | None = None
) -> None:
    """Pass an ``AsyncEngine`` (its sync engine is instrumented).

    Spans carry the parameterized statement (``$1`` placeholders) and never bound values; the
    SQL commenter stays off.
    """
    from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor

    SQLAlchemyInstrumentor().instrument(
        engine=engine.sync_engine,
        tracer_provider=tracer_provider,
        enable_commenter=False,
        # Remove once opentelemetry-instrumentation-sqlalchemy declares support for
        # SQLAlchemy 2.1 (the installed version is newer than its tested range).
        skip_dep_check=True,
    )


# -- metrics -----------------------------------------------------------------------------


class QueueDepthSource(Protocol):
    async def depth(self) -> int: ...


class QueueDepthReporter:
    """Reads the queue depth and records it on the ``qumind.queue.depth`` gauge."""

    def __init__(self, source: QueueDepthSource, provider: MeterProvider | None = None) -> None:
        meter = (provider or metrics.get_meter_provider()).get_meter(_TRACER_NAME)
        self._source = source
        self._gauge = meter.create_gauge(
            "qumind.queue.depth", description="Tasks waiting in the queue"
        )

    async def report(self) -> None:
        try:
            value = await self._source.depth()
        except (OSError, RuntimeError) as error:
            _log_state.warning("queue_depth_unavailable", error_type=type(error).__name__)
            return
        self._gauge.set(value)
