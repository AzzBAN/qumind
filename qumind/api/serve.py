"""``qumind-api`` entry point: serve the app factory with uvicorn. Bind address is config."""

import uvicorn

from qumind.core.config import Settings
from qumind.core.observability import configure_logging


def main() -> None:
    settings = Settings()  # type: ignore[call-arg]  # values come from env
    configure_logging()  # JSON logs with request_id; uvicorn's own logging is disabled below
    uvicorn.run(
        "qumind.api.app:build_app",
        factory=True,
        host=settings.api_host,
        port=settings.api_port,
        # The request-id/structlog middleware is the access log (uvicorn's prints paths).
        log_config=None,
        access_log=False,
    )
