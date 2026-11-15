"""structlog JSON logging with contextvar-bound correlation ids."""

import logging

import structlog
from structlog.contextvars import bind_contextvars, clear_contextvars, unbind_contextvars
from structlog.stdlib import BoundLogger


def configure_logging(level: str = "INFO") -> None:
    """Configure structlog to emit one JSON object per line on stdout."""
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelName(level.upper())),
        logger_factory=structlog.PrintLoggerFactory(file=None),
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
