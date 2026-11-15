"""Shared helpers for gateway tests: recording usage sink, zero-wait sleep, ticking clock."""

from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field

import httpx
import pytest

from qumind.core.config import ModelRetrySettings, ModelRole, ModelRoleSettings
from qumind.core.llm.gateway import ModelGateway
from qumind.core.llm.tokens import TokenEstimator, estimate_tokens
from qumind.core.usage_types import ModelCallUsage
from tests.fakes.model_server import DEFAULT_BASE_URL, FakeModelServer

GENERATOR_MODEL = "fake-generator"
VERIFIER_MODEL = "fake-verifier"
EMBEDDER_MODEL = "fake-embedder"
EMBEDDING_DIMENSIONS = 16
NO_JITTER_RETRY = ModelRetrySettings(
    max_attempts=3, backoff_multiplier_s=1.0, backoff_max_s=8.0, backoff_jitter_s=0.0
)


@dataclass
class RecordingRecorder:
    """``UsageRecorder`` that keeps every reported attempt in memory."""

    events: list[ModelCallUsage] = field(default_factory=list)

    async def record(self, usage: ModelCallUsage) -> None:
        self.events.append(usage)


@dataclass
class RecordingSleep:
    """Injected backoff sleep: records the requested waits and returns at once."""

    calls: list[float] = field(default_factory=list)

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


@dataclass
class TickingClock:
    """Monotonic fake clock advancing ``step_s`` per read (start + end = one step)."""

    step_s: float = 0.25
    now: float = 0.0

    def __call__(self) -> float:
        self.now += self.step_s
        return self.now


def role(model: str, *, base_url: str = DEFAULT_BASE_URL, **overrides: object) -> ModelRoleSettings:
    return ModelRoleSettings.model_validate({"base_url": base_url, "model": model, **overrides})


def default_models(**overrides: ModelRoleSettings) -> dict[ModelRole, ModelRoleSettings]:
    models = {
        ModelRole.GENERATOR: role(GENERATOR_MODEL),
        ModelRole.VERIFIER: role(VERIFIER_MODEL),
        ModelRole.EMBEDDER: role(EMBEDDER_MODEL),
    }
    return {**models, **{ModelRole(k): v for k, v in overrides.items()}}


def make_gateway(
    client: httpx.AsyncClient,
    models: Mapping[ModelRole, ModelRoleSettings] | None = None,
    *,
    retry: ModelRetrySettings = NO_JITTER_RETRY,
    sleep: RecordingSleep | None = None,
    clock: TickingClock | None = None,
    token_estimator: TokenEstimator = estimate_tokens,
) -> ModelGateway:
    return ModelGateway(
        models=default_models() if models is None else models,
        retry=retry,
        client=client,
        sleep=sleep or RecordingSleep(),
        clock=clock or TickingClock(),
        token_estimator=token_estimator,
    )


@pytest.fixture
def server() -> FakeModelServer:
    return FakeModelServer.with_default_models(embedding_dimensions=EMBEDDING_DIMENSIONS)


@pytest.fixture
async def client(server: FakeModelServer) -> AsyncIterator[httpx.AsyncClient]:
    async with server.client(timeout=None) as c:
        yield c


@pytest.fixture
def recorder() -> RecordingRecorder:
    return RecordingRecorder()


@pytest.fixture
def sleep() -> RecordingSleep:
    return RecordingSleep()
