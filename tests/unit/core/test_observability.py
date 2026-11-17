import io
import json

import pytest

from qumind.core.observability import bind_context, clear_context, configure_logging, get_logger


def test_logger_binds_request_and_job_ids(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="INFO")
    clear_context()
    bind_context(request_id="req-1", job_id="job-1", namespace_id="ns-1")

    get_logger("t").info("hello", extra_key=1)

    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["request_id"] == "req-1"
    assert line["job_id"] == "job-1"
    assert line["namespace_id"] == "ns-1"
    assert line["event"] == "hello"
    assert line["level"] == "info"
    assert "timestamp" in line


def test_clear_context_removes_bound_ids(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="INFO")
    bind_context(request_id="req-1")
    clear_context()

    get_logger("t").info("after")

    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert "request_id" not in line


def test_configure_logging_writes_to_the_given_stream(capsys: pytest.CaptureFixture[str]) -> None:
    stream = io.StringIO()
    configure_logging(stream=stream)

    get_logger("t").info("hello")

    assert '"event": "hello"' in stream.getvalue()
    assert capsys.readouterr().out == ""
    configure_logging()
