from collections.abc import Iterator

import pytest
import structlog


@pytest.fixture(autouse=True)
def _restore_structlog_defaults() -> Iterator[None]:
    """``configure_logging`` is global; keep one test's level from filtering another's logs."""
    yield
    structlog.reset_defaults()
