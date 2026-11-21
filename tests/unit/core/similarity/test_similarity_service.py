"""Unit tests for ``qumind.core.similarity`` (spec §6.8 block 4, D36, D38; plan P2B-08)."""

import asyncio
import io
import logging
import math
import threading
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from qumind.core.config import ModelRole, Settings, SimilaritySettings
from qumind.core.llm.embedder import Embedder
from qumind.core.llm.errors import ModelUnavailable
from qumind.core.llm.gateway import ModelGateway
from qumind.core.llm.schemas import Embeddings
from qumind.core.llm.usage import UsageRecorder
from qumind.core.observability import configure_logging
from qumind.core.similarity import (
    MAX_PAIRS_TOO_LARGE_REASON,
    TEXT_TOO_LONG_REASON,
    TOO_MANY_TEXTS_REASON,
    TOTAL_TOO_LARGE_REASON,
    InvalidSimilarityRequest,
    SimilarityPair,
    SimilarityRequest,
    SimilarityResult,
    SimilarityService,
    cosine_similarity,
)
from tests.fakes.model_server import FakeModelServer, HttpError
from tests.unit.core.llm.conftest import (
    EMBEDDER_MODEL,
    EMBEDDING_DIMENSIONS,
    RecordingRecorder,
    make_gateway,
    role,
)

_REQUIRED_SETTINGS_ENV = {
    "QUMIND_DATABASE_URL": "postgresql+asyncpg://app:x@localhost:5432/qumind",
    "QUMIND_ADMIN_DATABASE_URL": "postgresql+asyncpg://admin:x@localhost:5432/qumind",
    "QUMIND_REDIS_URL": "redis://localhost:6379/0",
    "QUMIND_API_KEY_PEPPER": "fake-pepper",
    "QUMIND_SECRET_ENCRYPTION_KEY": "fake-encryption-key",
}


class _FixedEmbedder:
    """Deterministic embedder returning scripted vectors for numerical edge-case tests."""

    def __init__(
        self, vectors_by_text: Mapping[str, tuple[float, ...]], model: str = "fixed-emb"
    ) -> None:
        self._vectors = dict(vectors_by_text)
        self._model = model
        self.calls: list[tuple[str, ...]] = []

    @property
    def model(self) -> str:
        return self._model

    async def embed(self, texts: Sequence[str], *, recorder: UsageRecorder) -> Embeddings:
        del recorder
        batch = tuple(texts)
        self.calls.append(batch)
        return Embeddings(
            model=self._model,
            vectors=tuple(self._vectors[text] for text in batch),
        )


@pytest.fixture
def server() -> FakeModelServer:
    return FakeModelServer.with_default_models(embedding_dimensions=EMBEDDING_DIMENSIONS)


@pytest.fixture
async def client(server: FakeModelServer) -> AsyncIterator[httpx.AsyncClient]:
    async with server.client(timeout=None) as http_client:
        yield http_client


@pytest.fixture
def gateway(client: httpx.AsyncClient) -> ModelGateway:
    return make_gateway(client, {ModelRole.EMBEDDER: role(EMBEDDER_MODEL)})


@pytest.fixture
def embedder(gateway: ModelGateway) -> Embedder:
    return Embedder(gateway, dimensions=EMBEDDING_DIMENSIONS)


@pytest.fixture
def service(embedder: Embedder) -> SimilarityService:
    return SimilarityService(embedder, SimilaritySettings())


@pytest.fixture
def recorder() -> RecordingRecorder:
    return RecordingRecorder()


# --- core similarity scoring ---------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Photosynthesis converts sunlight into chemical energy in plant cells.",
        "Fotosintesis mengubah energi cahaya matahari menjadi energi kimia pada tumbuhan.",
    ],
    ids=["en", "id"],
)
async def test_identical_texts_score_one(
    service: SimilarityService, recorder: RecordingRecorder, text: str
) -> None:
    request = SimilarityRequest(texts=(text, text), min_score=1.0)

    result = await service.score_pairs(request, recorder=recorder)

    assert result == SimilarityResult(
        embedding_model=EMBEDDER_MODEL,
        pairs=(SimilarityPair(a=0, b=1, score=1.0),),
    )


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (
            "Photosynthesis converts sunlight into chemical energy in chloroplasts.",
            "Quarterly tax filings require audited ledger balances and depreciation schedules.",
        ),
        (
            "Fotosintesis mengubah energi cahaya menjadi glukosa pada kloroplas daun.",
            "Laporan pajak kuartalan memerlukan neraca akuntansi dan jadwal penyusutan aset.",
        ),
    ],
    ids=["en", "id"],
)
async def test_unrelated_texts_score_below_threshold(
    service: SimilarityService, recorder: RecordingRecorder, first: str, second: str
) -> None:
    request = SimilarityRequest(texts=(first, second), min_score=0.8)

    result = await service.score_pairs(request, recorder=recorder)

    assert result.embedding_model == EMBEDDER_MODEL
    assert result.pairs == ()


async def test_pairs_sorted_by_score_descending(recorder: RecordingRecorder) -> None:
    # Two pairs tie at score 1.0 ((0, 2) and (1, 3)) and two tie at 0.5 ((0, 1) and (2, 3))
    # so we prove both descending score order and deterministic (a, b) tie-breaking.
    sqrt3 = math.sqrt(3.0)
    fixed = _FixedEmbedder(
        {
            "t0": (1.0, 0.0),
            "t1": (0.5, sqrt3 / 2.0),
            "t2": (1.0, 0.0),
            "t3": (0.5, sqrt3 / 2.0),
            "t4": (0.8, 0.6),
        }
    )
    svc = SimilarityService(fixed, SimilaritySettings())
    request = SimilarityRequest(texts=("t0", "t1", "t2", "t3", "t4"), min_score=0.5)

    result = await svc.score_pairs(request, recorder=recorder)

    scores = [pair.score for pair in result.pairs]
    assert scores == sorted(scores, reverse=True)
    # Score 1.0 ties: (0, 2) before (1, 3).
    assert [(p.a, p.b) for p in result.pairs[:2]] == [(0, 2), (1, 3)]
    # Next: (1, 4) and (3, 4) with score 0.4 + 0.3*sqrt(3) ~= 0.9196 -> (1, 4) before (3, 4).
    assert [(p.a, p.b) for p in result.pairs[2:4]] == [(1, 4), (3, 4)]
    # Next: (0, 4) and (2, 4) with score 0.8 -> (0, 4) before (2, 4).
    assert [(p.a, p.b) for p in result.pairs[4:6]] == [(0, 4), (2, 4)]
    # Lowest >= 0.5: (0, 1), (0, 3), (1, 2), (2, 3) all score 0.5 -> sorted by (a, b).
    assert [(p.a, p.b) for p in result.pairs[6:]] == [(0, 1), (0, 3), (1, 2), (2, 3)]


async def test_against_compares_cross_set_only(recorder: RecordingRecorder) -> None:
    # Identical entries exist within `texts` (0 == 1) and within `against` (0 == 1),
    # yet only cross-set pairs (a in texts, b in against) may appear.
    fixed = _FixedEmbedder(
        {
            "alpha": (1.0, 0.0),
            "beta": (0.0, 1.0),
            "gamma": (0.6, 0.8),
        }
    )
    svc = SimilarityService(fixed, SimilaritySettings())
    request = SimilarityRequest(
        texts=("alpha", "alpha", "beta"),
        against=("beta", "gamma", "beta"),
        min_score=0.5,
    )

    result = await svc.score_pairs(request, recorder=recorder)

    assert [(p.a, p.b) for p in result.pairs] == [
        (2, 0),  # beta vs beta = 1.0
        (2, 2),  # beta vs beta = 1.0
        (2, 1),  # beta vs gamma = 0.8
        (0, 1),  # alpha vs gamma = 0.6
        (1, 1),  # alpha vs gamma = 0.6
    ]
    assert result.pairs[0].score == 1.0
    assert result.pairs[2].score == pytest.approx(0.8)
    assert result.pairs[3].score == pytest.approx(0.6)


async def test_without_against_pairs_are_a_lt_b(
    service: SimilarityService, recorder: RecordingRecorder
) -> None:
    texts = (
        "Air mendidih pada suhu seratus derajat Celsius.",
        "Air mendidih pada suhu seratus derajat Celsius.",
        "Air mendidih pada suhu seratus derajat Celsius.",
    )
    request = SimilarityRequest(texts=texts, min_score=0.0)

    result = await service.score_pairs(request, recorder=recorder)

    assert [(p.a, p.b) for p in result.pairs] == [(0, 1), (0, 2), (1, 2)]
    assert all(0 <= p.a < p.b < len(texts) for p in result.pairs)


# --- request schema & deployment limits ----------------------------------------------------


def test_min_score_required() -> None:
    with pytest.raises(ValidationError):
        SimilarityRequest.model_validate({"texts": ["a", "b"]})

    with pytest.raises(ValidationError):
        SimilarityRequest.model_validate({"texts": ["a", "b"], "min_score": None})


@pytest.mark.parametrize("bad_min_score", [-0.01, 1.01, float("nan"), float("inf"), float("-inf")])
def test_min_score_bounds_enforced(bad_min_score: float) -> None:
    with pytest.raises(ValidationError):
        SimilarityRequest(texts=("a", "b"), min_score=bad_min_score)


def test_empty_texts_and_empty_against_rejected() -> None:
    with pytest.raises(ValidationError):
        SimilarityRequest(texts=(), min_score=0.5)

    # Empty `against` must never silently flip to self-comparison.
    with pytest.raises(ValidationError):
        SimilarityRequest(texts=("a", "a"), against=(), min_score=0.5)


@pytest.mark.parametrize(
    ("request_kwargs", "settings", "expected_reason", "expected_field"),
    [
        (
            {"texts": ("a", "b", "c", "d"), "min_score": 0.5},
            SimilaritySettings(max_texts=3),
            TOO_MANY_TEXTS_REASON,
            "texts",
        ),
        (
            {"texts": ("a",), "against": ("x", "y", "z", "w"), "min_score": 0.5},
            SimilaritySettings(max_texts=3),
            TOO_MANY_TEXTS_REASON,
            "against",
        ),
        (
            {"texts": ("ok", "x" * 11), "min_score": 0.5},
            SimilaritySettings(max_text_chars=10),
            TEXT_TOO_LONG_REASON,
            "texts",
        ),
        (
            {"texts": ("ok",), "against": ("y" * 11,), "min_score": 0.5},
            SimilaritySettings(max_text_chars=10),
            TEXT_TOO_LONG_REASON,
            "against",
        ),
        (
            {"texts": ("a" * 6, "b" * 6), "min_score": 0.5},
            SimilaritySettings(max_text_chars=10, max_total_chars=10),
            TOTAL_TOO_LARGE_REASON,
            "texts",
        ),
        (
            {"texts": ("a" * 6,), "against": ("b" * 6, "c" * 6), "min_score": 0.5},
            SimilaritySettings(max_text_chars=10, max_total_chars=10),
            TOTAL_TOO_LARGE_REASON,
            "against",
        ),
        (
            {"texts": ("a", "b"), "min_score": 0.5, "max_pairs": 11},
            SimilaritySettings(max_pairs=10),
            MAX_PAIRS_TOO_LARGE_REASON,
            None,
        ),
    ],
    ids=[
        "too_many_texts",
        "too_many_against",
        "text_too_long",
        "against_text_too_long",
        "total_too_large",
        "against_total_too_large",
        "max_pairs_too_large",
    ],
)
async def test_text_limits_enforced(
    server: FakeModelServer,
    embedder: Embedder,
    recorder: RecordingRecorder,
    request_kwargs: dict[str, Any],
    settings: SimilaritySettings,
    expected_reason: str,
    expected_field: str | None,
) -> None:
    svc = SimilarityService(embedder, settings)
    request = SimilarityRequest(**request_kwargs)

    with pytest.raises(InvalidSimilarityRequest) as raised:
        await svc.score_pairs(request, recorder=recorder)

    assert raised.value.code == "validation_error"
    assert raised.value.data["reason"] == expected_reason
    if expected_field is not None:
        assert raised.value.data["field"] == expected_field
    assert server.requests == ()
    assert recorder.events == []


async def test_against_has_independent_total_char_limit(
    embedder: Embedder, recorder: RecordingRecorder
) -> None:
    # `texts` has 8 chars and `against` has 8 chars; each is within max_total_chars=10
    # ("optional against (same limits)"), so the request succeeds.
    svc = SimilarityService(embedder, SimilaritySettings(max_text_chars=10, max_total_chars=10))
    request = SimilarityRequest(texts=("abcd", "efgh"), against=("abcd", "ijkl"), min_score=0.9)

    result = await svc.score_pairs(request, recorder=recorder)

    assert [(p.a, p.b) for p in result.pairs] == [(0, 0)]


# --- batching, usage recording, and fault propagation --------------------------------------


async def test_usage_recorded_per_embedding_call(
    server: FakeModelServer, client: httpx.AsyncClient, recorder: RecordingRecorder
) -> None:
    # Gateway batch_size=2 with 5 texts -> 3 batches, each metered separately.
    gw = make_gateway(client, {ModelRole.EMBEDDER: role(EMBEDDER_MODEL, batch_size=2)})
    emb = Embedder(gw, dimensions=EMBEDDING_DIMENSIONS)
    svc = SimilarityService(emb, SimilaritySettings())
    request = SimilarityRequest(
        texts=("text zero", "text one", "text two"),
        against=("text three", "text four"),
        min_score=0.0,
    )

    result = await svc.score_pairs(request, recorder=recorder)

    assert result.embedding_model == EMBEDDER_MODEL
    assert len(server.requests) == 3
    assert len(recorder.events) == 3
    assert all(e.role is ModelRole.EMBEDDER for e in recorder.events)
    assert all(e.model == EMBEDDER_MODEL for e in recorder.events)
    assert all(e.is_success for e in recorder.events)


async def test_model_unavailable_propagates(
    server: FakeModelServer,
    service: SimilarityService,
    recorder: RecordingRecorder,
) -> None:
    server.script(EMBEDDER_MODEL, HttpError(503), HttpError(503), HttpError(503))
    request = SimilarityRequest(texts=("alpha", "beta"), min_score=0.5)

    with pytest.raises(ModelUnavailable):
        await service.score_pairs(request, recorder=recorder)

    assert len(recorder.events) == 3
    assert all(not e.is_success for e in recorder.events)


# --- no text logged or echoed --------------------------------------------------------------


async def test_text_never_logged(
    embedder: Embedder,
    recorder: RecordingRecorder,
    caplog: pytest.LogCaptureFixture,
) -> None:
    canary_a = "CANARY_SECRET_ALPHA_9f42b1"
    canary_b = "CANARY_SECRET_BETA_7c81d3"
    stream = io.StringIO()
    configure_logging(level="DEBUG", stream=stream)
    try:
        with caplog.at_level(logging.DEBUG):
            svc = SimilarityService(embedder, SimilaritySettings(max_text_chars=40))
            await svc.score_pairs(
                SimilarityRequest(
                    texts=(canary_a, "plain text"),
                    against=(canary_b,),
                    min_score=0.0,
                ),
                recorder=recorder,
            )

            # Also verify error paths never leak text in logs or exception fields.
            strict_svc = SimilarityService(embedder, SimilaritySettings(max_text_chars=5))
            with pytest.raises(InvalidSimilarityRequest) as raised:
                await strict_svc.score_pairs(
                    SimilarityRequest(texts=(canary_a,), min_score=0.5), recorder=recorder
                )
            assert canary_a not in raised.value.message
            assert canary_a not in str(raised.value.data)
    finally:
        configure_logging()

    structlog_output = stream.getvalue()
    assert "similarity_pairs_scored" in structlog_output
    assert canary_a not in structlog_output
    assert canary_b not in structlog_output
    assert canary_a not in caplog.text
    assert canary_b not in caplog.text


# --- edge cases ----------------------------------------------------------------------------


async def test_max_pairs_truncates_after_sorting(recorder: RecordingRecorder) -> None:
    # Pair scores >= 0.5: (0, 2)=1.0, (0, 1)=0.8, (1, 2)=0.8, (0, 3)=0.6, (2, 3)=0.6.
    # (0, 2) is generated after (0, 1) so returning [(0, 2), (0, 1)] proves sort-then-slice.
    fixed = _FixedEmbedder(
        {
            "a": (1.0, 0.0),
            "b": (0.8, 0.6),
            "c": (1.0, 0.0),
            "d": (0.6, -0.8),
        }
    )
    svc = SimilarityService(fixed, SimilaritySettings())
    request = SimilarityRequest(texts=("a", "b", "c", "d"), min_score=0.5, max_pairs=2)

    result = await svc.score_pairs(request, recorder=recorder)

    assert len(result.pairs) == 2
    assert [(p.a, p.b) for p in result.pairs] == [(0, 2), (0, 1)]
    assert result.pairs[0].score == 1.0
    assert result.pairs[1].score == pytest.approx(0.8)


async def test_single_text_without_against_returns_empty_without_embed_call(
    server: FakeModelServer,
    embedder: Embedder,
    recorder: RecordingRecorder,
) -> None:
    svc = SimilarityService(embedder, SimilaritySettings(max_text_chars=20))

    result = await svc.score_pairs(
        SimilarityRequest(texts=("only one",), min_score=0.5), recorder=recorder
    )

    assert result == SimilarityResult(embedding_model=EMBEDDER_MODEL, pairs=())
    assert server.requests == ()
    assert recorder.events == []

    # Limits still run even for a single text.
    with pytest.raises(InvalidSimilarityRequest) as raised:
        await svc.score_pairs(
            SimilarityRequest(texts=("x" * 21,), min_score=0.5), recorder=recorder
        )
    assert raised.value.data["reason"] == TEXT_TOO_LONG_REASON


async def test_score_pairs_offloads_scoring_to_worker_thread(
    monkeypatch: pytest.MonkeyPatch,
    recorder: RecordingRecorder,
) -> None:
    real_to_thread = asyncio.to_thread
    main_thread_id = threading.get_ident()
    worker_thread_ids: list[int] = []

    async def spy_to_thread(func: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
        def _run() -> Any:
            worker_thread_ids.append(threading.get_ident())
            return func(*args, **kwargs)

        return await real_to_thread(_run)

    monkeypatch.setattr(asyncio, "to_thread", spy_to_thread)

    fixed = _FixedEmbedder(
        {
            "a": (1.0, 0.0),
            "b": (0.8, 0.6),
            "c": (1.0, 0.0),
        }
    )
    svc = SimilarityService(fixed, SimilaritySettings())

    # Within-set scoring offloads to a worker thread with deterministic ordering.
    within_result = await svc.score_pairs(
        SimilarityRequest(texts=("a", "b", "c"), min_score=0.5),
        recorder=recorder,
    )
    assert [(p.a, p.b) for p in within_result.pairs] == [(0, 2), (0, 1), (1, 2)]
    assert len(worker_thread_ids) == 1
    assert worker_thread_ids[0] != main_thread_id

    # Cross-set scoring also offloads to a worker thread with deterministic ordering.
    cross_result = await svc.score_pairs(
        SimilarityRequest(texts=("a", "b"), against=("c", "b"), min_score=0.5),
        recorder=recorder,
    )
    assert [(p.a, p.b) for p in cross_result.pairs] == [(0, 0), (1, 1), (0, 1), (1, 0)]
    assert len(worker_thread_ids) == 2
    assert worker_thread_ids[1] != main_thread_id

    # Single-text short-circuit does not invoke asyncio.to_thread.
    single_result = await svc.score_pairs(
        SimilarityRequest(texts=("a",), min_score=0.5),
        recorder=recorder,
    )
    assert single_result == SimilarityResult(embedding_model="fixed-emb", pairs=())
    assert len(worker_thread_ids) == 2


async def test_zero_norm_and_non_finite_vectors_score_zero(recorder: RecordingRecorder) -> None:
    fixed = _FixedEmbedder(
        {
            "zero": (0.0, 0.0),
            "nan": (float("nan"), 1.0),
            "inf": (float("inf"), 0.0),
            "unit": (1.0, 0.0),
        }
    )
    svc = SimilarityService(fixed, SimilaritySettings())

    zero_thresh = await svc.score_pairs(
        SimilarityRequest(texts=("zero", "nan", "inf", "unit"), min_score=0.0),
        recorder=recorder,
    )
    assert all(p.score == 0.0 for p in zero_thresh.pairs)

    nonzero_thresh = await svc.score_pairs(
        SimilarityRequest(texts=("zero", "nan", "inf", "unit"), min_score=0.01),
        recorder=recorder,
    )
    assert nonzero_thresh.pairs == ()


def test_cosine_similarity_clamps_rounding_drift_and_validates_length() -> None:
    # [1, 1, 1] normalized and dotted with itself produces 1.0000000000000002 before clamping.
    v = (1.0, 1.0, 1.0)
    neg_v = (-1.0, -1.0, -1.0)
    assert cosine_similarity(v, v) == 1.0
    assert cosine_similarity(v, neg_v) == -1.0
    assert cosine_similarity((0.0, 0.0), (1.0, 0.0)) == 0.0
    assert cosine_similarity((1e200, 1e200), (1e200, 1e200)) == 1.0
    assert cosine_similarity((1e308, 1e308), (1.0, 0.0)) == pytest.approx(math.sqrt(0.5))
    assert cosine_similarity((1.5e308, 1.5e308), (1.0, 0.0)) == 0.0

    with pytest.raises(ValueError, match="length"):
        cosine_similarity((1.0, 0.0), (1.0,))


def test_similarity_settings_defaults_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in _REQUIRED_SETTINGS_ENV.items():
        monkeypatch.setenv(key, value)

    default_settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert default_settings.similarity == SimilaritySettings(
        max_texts=200,
        max_text_chars=2000,
        max_total_chars=100_000,
        max_pairs=1000,
    )

    monkeypatch.setenv("QUMIND_SIMILARITY__MAX_TEXTS", "50")
    monkeypatch.setenv("QUMIND_SIMILARITY__MAX_TEXT_CHARS", "500")
    monkeypatch.setenv("QUMIND_SIMILARITY__MAX_TOTAL_CHARS", "10000")
    monkeypatch.setenv("QUMIND_SIMILARITY__MAX_PAIRS", "250")

    overridden = Settings(_env_file=None)  # type: ignore[call-arg]
    assert overridden.similarity == SimilaritySettings(
        max_texts=50,
        max_text_chars=500,
        max_total_chars=10_000,
        max_pairs=250,
    )
