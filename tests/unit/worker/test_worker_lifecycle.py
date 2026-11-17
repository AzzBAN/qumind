"""``on_startup`` / ``on_shutdown`` of the arq worker, driven with a fake runtime."""

from dataclasses import dataclass, field
from typing import Any

import pytest

from qumind.core.observability import QueueDepthReporter
from qumind.worker import main as worker_main
from tests.unit.api.conftest import make_settings

STARTUP_BOOM = "embedding dimension mismatch"


@dataclass
class FakeRuntime:
    handlers: object = field(default_factory=object)
    database: object = field(default_factory=lambda: type("Db", (), {"engine": object()})())
    closed: int = 0

    async def aclose(self) -> None:
        self.closed += 1


class Rig:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, tracing: bool, fail: bool) -> None:
        self.runtime = FakeRuntime()
        self.instrumented: list[str] = []
        self.verified: list[object] = []

        def fake_build(*_args: Any, **_kwargs: Any) -> tuple[FakeRuntime, object]:
            return self.runtime, "embedder"

        async def fake_verify(database: object, embedder: object) -> None:
            self.verified.append(embedder)
            if fail:
                raise RuntimeError(STARTUP_BOOM)

        monkeypatch.setattr(worker_main, "build_runtime", fake_build)
        monkeypatch.setattr(worker_main, "verify_embedding_setup", fake_verify)
        monkeypatch.setattr(worker_main, "configure_logging", lambda: None)
        monkeypatch.setattr(worker_main, "configure_telemetry", lambda **_kw: tracing)
        monkeypatch.setattr(worker_main, "instrument_httpx", lambda: self.instrumented.append("h"))
        monkeypatch.setattr(
            worker_main, "instrument_sqlalchemy", lambda _e: self.instrumented.append("s")
        )
        built = worker_main.build_worker_settings(make_settings())
        self.on_startup = built["on_startup"]
        self.on_shutdown = built["on_shutdown"]
        self.ctx: dict[str, Any] = {"redis": object()}


async def test_startup_publishes_handlers_and_shutdown_closes_the_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rig = Rig(monkeypatch, tracing=False, fail=False)

    await rig.on_startup(rig.ctx)
    await rig.on_shutdown(rig.ctx)

    assert rig.ctx["runtime"] is rig.runtime
    assert rig.ctx["handlers"] is rig.runtime.handlers
    assert rig.verified == ["embedder"]
    assert "queue_depth" not in rig.ctx
    assert rig.instrumented == []
    assert rig.runtime.closed == 1


async def test_startup_with_tracing_instruments_and_reports_queue_depth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rig = Rig(monkeypatch, tracing=True, fail=False)

    await rig.on_startup(rig.ctx)

    assert rig.instrumented == ["h", "s"]
    assert isinstance(rig.ctx["queue_depth"], QueueDepthReporter)


async def test_failed_embedding_check_closes_the_runtime_and_aborts_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rig = Rig(monkeypatch, tracing=False, fail=True)

    with pytest.raises(RuntimeError, match=STARTUP_BOOM):
        await rig.on_startup(rig.ctx)

    assert rig.runtime.closed == 1
    assert "runtime" not in rig.ctx
    assert "handlers" not in rig.ctx


async def test_shutdown_without_a_started_runtime_is_a_noop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rig = Rig(monkeypatch, tracing=False, fail=False)

    await rig.on_shutdown(rig.ctx)

    assert rig.runtime.closed == 0
