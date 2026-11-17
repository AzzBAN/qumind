"""FastAPI request tracing. Lives in ``api/`` because ``core`` must not import FastAPI."""

from fastapi import FastAPI
from opentelemetry.sdk.trace import TracerProvider


def instrument_fastapi(app: FastAPI, *, tracer_provider: TracerProvider | None = None) -> None:
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    FastAPIInstrumentor.instrument_app(app, tracer_provider=tracer_provider)
