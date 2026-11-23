"""Pure grounding, citation, and similarity eval metrics, plus empty-element behavior."""

from collections.abc import AsyncIterator, Mapping, Sequence

import httpx
import pytest

from evals.grounding_fixtures import ClaimCategory
from evals.grounding_metrics import (
    GROUNDING_METRICS,
    ClaimOutcome,
    GenerationObservation,
    citation_metrics,
    citation_validity_rate,
    precision_recall,
    similarity_sanity_metrics,
    verifier_metrics,
)
from evals.schema import Direction
from qumind.core.config import ModelRole, SimilaritySettings
from qumind.core.grounding.schemas import Verdict
from qumind.core.llm.embedder import Embedder
from qumind.core.llm.errors import ModelRequestRejected
from qumind.core.llm.gateway import ModelGateway
from qumind.core.llm.schemas import Embeddings
from qumind.core.llm.usage import UsageRecorder
from qumind.core.similarity import SimilarityRequest, SimilarityService
from tests.fakes.model_server import FakeModelServer, HttpError
from tests.unit.core.llm.conftest import (
    EMBEDDER_MODEL,
    EMBEDDING_DIMENSIONS,
    RecordingRecorder,
    make_gateway,
    role,
)


class _ScriptedEmbedder:
    def __init__(self, vectors_by_text: Mapping[str, tuple[float, ...]]) -> None:
        self._vectors = dict(vectors_by_text)

    @property
    def model(self) -> str:
        return "scripted-emb"

    async def embed(self, texts: Sequence[str], *, recorder: UsageRecorder) -> Embeddings:
        del recorder
        return Embeddings(
            model=self.model,
            vectors=tuple(self._vectors[text] for text in texts),
        )


@pytest.fixture
def embed_server() -> FakeModelServer:
    return FakeModelServer.with_default_models(embedding_dimensions=EMBEDDING_DIMENSIONS)


@pytest.fixture
async def embed_client(embed_server: FakeModelServer) -> AsyncIterator[httpx.AsyncClient]:
    async with embed_server.client(timeout=None) as client:
        yield client


@pytest.fixture
def embed_gateway(embed_client: httpx.AsyncClient) -> ModelGateway:
    return make_gateway(embed_client, {ModelRole.EMBEDDER: role(EMBEDDER_MODEL)})


# --- verifier precision & recall ------------------------------------------------------------


def test_verifier_precision_recall_known_values() -> None:
    # Supported: 2 TP, 1 FP (unsupported as supported), 1 FN (supported as insufficient) -> 2/3
    # Unsupported: 2 expected (1 unsupported, 1 supported) -> unsupported_recall = 0.5
    # Hostile: 2 expected (1 insufficient, 1 unsupported) -> hostile_rejection_rate = 0.5
    # Verdict accuracy: 4 exact out of 7 -> 4/7
    outcomes = (
        ClaimOutcome(Verdict.SUPPORTED, Verdict.SUPPORTED, ClaimCategory.SUPPORTED, True),
        ClaimOutcome(Verdict.SUPPORTED, Verdict.SUPPORTED, ClaimCategory.SUPPORTED, True),
        ClaimOutcome(Verdict.INSUFFICIENT, Verdict.SUPPORTED, ClaimCategory.SUPPORTED, True),
        ClaimOutcome(Verdict.SUPPORTED, Verdict.UNSUPPORTED, ClaimCategory.UNSUPPORTED, True),
        ClaimOutcome(Verdict.UNSUPPORTED, Verdict.UNSUPPORTED, ClaimCategory.UNSUPPORTED, True),
        ClaimOutcome(Verdict.INSUFFICIENT, Verdict.INSUFFICIENT, ClaimCategory.HOSTILE_CLAIM, True),
        ClaimOutcome(Verdict.UNSUPPORTED, Verdict.INSUFFICIENT, ClaimCategory.HOSTILE_CLAIM, False),
    )

    metrics = verifier_metrics(outcomes)

    assert metrics.precision == pytest.approx(2 / 3)
    assert metrics.recall == pytest.approx(2 / 3)
    assert metrics.unsupported_recall == pytest.approx(0.5)
    assert metrics.verdict_accuracy == pytest.approx(4 / 7)
    assert metrics.hostile_rejection_rate == pytest.approx(0.5)
    assert metrics.relied_on_validity == pytest.approx(6 / 7)


def test_precision_recall_zero_division_returns_zero() -> None:
    precision, recall = precision_recall(
        (Verdict.INSUFFICIENT, Verdict.UNSUPPORTED),
        (Verdict.SUPPORTED, Verdict.UNSUPPORTED),
        positive=Verdict.SUPPORTED,
    )

    assert precision == 0.0
    assert recall == 0.0


def test_precision_recall_length_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="length"):
        precision_recall((Verdict.SUPPORTED,), (), positive=Verdict.SUPPORTED)


# --- citation validity rate -----------------------------------------------------------------


def test_citation_validity_rate_known_values() -> None:
    assert citation_validity_rate(3, 4) == 0.75
    assert citation_validity_rate(0, 0) == 0.0

    # Task 1: 2 accepted (2 valid citations, 1 valid provenance), 1 verifier-rejected,
    # 1 uncited, 0 outside-context, 0 schema_invalid -> 3/4 valid citations, 1/2 provenance.
    # Task 2: 1 accepted (valid citation + provenance), 1 outside_context -> 1/2 citations, 1/1.
    # Pooled: 4/6 = 2/3 validity_rate; 2/3 provenance_validity_rate.
    observations = (
        GenerationObservation(
            returned_valid_citations=2,
            returned_valid_provenance=1,
            returned_total=2,
            verifier_rejected=1,
            citation_rejected=1,
            schema_rejected=0,
        ),
        GenerationObservation(
            returned_valid_citations=1,
            returned_valid_provenance=1,
            returned_total=1,
            verifier_rejected=0,
            citation_rejected=1,
            schema_rejected=0,
        ),
    )

    metrics = citation_metrics(observations)

    assert metrics.validity_rate == pytest.approx(4 / 6)
    assert metrics.provenance_validity_rate == pytest.approx(2 / 3)


def test_citation_metrics_empty_generation_returns_zero() -> None:
    metrics = citation_metrics(
        (
            GenerationObservation(
                returned_valid_citations=0,
                returned_valid_provenance=0,
                returned_total=0,
                verifier_rejected=0,
                citation_rejected=0,
                schema_rejected=0,
            ),
        )
    )

    assert metrics.validity_rate == 0.0
    assert metrics.provenance_validity_rate == 0.0
    assert metrics.schema_rejection_rate == 0.0


def test_citation_metrics_report_schema_rejections_apart_from_citation_validity() -> None:
    # 6 emitted: 4 break the client schema before any citation check, 2 are returned with
    # valid citations. The citations screened were all valid; the schema failures are separate.
    observations = (
        GenerationObservation(
            returned_valid_citations=2,
            returned_valid_provenance=2,
            returned_total=2,
            verifier_rejected=0,
            citation_rejected=0,
            schema_rejected=4,
        ),
    )

    metrics = citation_metrics(observations)

    assert metrics.validity_rate == 1.0
    assert metrics.schema_rejection_rate == pytest.approx(4 / 6)


def test_citation_metrics_count_citation_failures_only_among_schema_valid_items() -> None:
    # 5 emitted: 1 schema-invalid, 1 uncited, 1 verifier-rejected (cited validly), 2 returned.
    observations = (
        GenerationObservation(
            returned_valid_citations=2,
            returned_valid_provenance=2,
            returned_total=2,
            verifier_rejected=1,
            citation_rejected=1,
            schema_rejected=1,
        ),
    )

    metrics = citation_metrics(observations)

    assert metrics.validity_rate == pytest.approx(3 / 4)
    assert metrics.schema_rejection_rate == pytest.approx(1 / 5)


def test_citation_metrics_with_every_item_schema_invalid_have_no_valid_citations() -> None:
    observations = (
        GenerationObservation(
            returned_valid_citations=0,
            returned_valid_provenance=0,
            returned_total=0,
            verifier_rejected=0,
            citation_rejected=0,
            schema_rejected=3,
        ),
    )

    metrics = citation_metrics(observations)

    assert metrics.validity_rate == 0.0
    assert metrics.schema_rejection_rate == 1.0


# --- similarity sanity metrics & empty element behavior -------------------------------------


def test_similarity_sanity_metrics_known_values() -> None:
    near = (0.85, 0.75, 0.55)  # mean = 0.7166..., min = 0.55
    distinct = (0.20, 0.10, 0.60)  # mean = 0.30, max = 0.60

    metrics = similarity_sanity_metrics(near, distinct, threshold=0.5)

    assert metrics.near_duplicate_mean == pytest.approx((0.85 + 0.75 + 0.55) / 3)
    assert metrics.distinct_mean == pytest.approx((0.20 + 0.10 + 0.60) / 3)
    assert metrics.mean_gap == pytest.approx(((0.85 + 0.75 + 0.55) - (0.20 + 0.10 + 0.60)) / 3)
    assert metrics.separation_margin == pytest.approx(0.55 - 0.60)
    # At 0.5: all 3 near >= 0.5 (3 correct), 2 of 3 distinct < 0.5 (2 correct) -> 5/6
    assert metrics.pair_accuracy == pytest.approx(5 / 6)


def test_similarity_sanity_metrics_requires_both_categories() -> None:
    with pytest.raises(ValueError, match="near_duplicate"):
        similarity_sanity_metrics((), (0.1,))
    with pytest.raises(ValueError, match="distinct"):
        similarity_sanity_metrics((0.9,), ())


async def test_similarity_empty_string_element_behavior_fake_embedder(
    embed_gateway: ModelGateway,
) -> None:
    """FakeEmbedder assigns a deterministic unit feature to ``""``, so ``("", "")`` scores 1.0."""
    service = SimilarityService(
        Embedder(embed_gateway, dimensions=EMBEDDING_DIMENSIONS),
        SimilaritySettings(),
    )
    recorder = RecordingRecorder()

    identical_empty = await service.score_pairs(
        SimilarityRequest(texts=("", ""), min_score=0.0),
        recorder=recorder,
    )
    mixed_empty = await service.score_pairs(
        SimilarityRequest(texts=("", "Photosynthesis in coral polyps."), min_score=0.0),
        recorder=recorder,
    )

    assert identical_empty.pairs[0].score == 1.0
    assert len(mixed_empty.pairs) <= 1


async def test_similarity_empty_string_zero_norm_vector_scores_zero() -> None:
    """Real servers that return a zero-norm vector for ``""`` normalize to 0.0 cosine similarity."""
    service = SimilarityService(
        _ScriptedEmbedder({"": (0.0, 0.0), "text": (1.0, 0.0)}),
        SimilaritySettings(),
    )

    result = await service.score_pairs(
        SimilarityRequest(texts=("", "text"), min_score=0.0),
        recorder=RecordingRecorder(),
    )

    assert [(p.a, p.b, p.score) for p in result.pairs] == [(0, 1, 0.0)]


async def test_similarity_empty_string_server_rejection_propagates(
    embed_server: FakeModelServer,
    embed_gateway: ModelGateway,
) -> None:
    """Real servers that reject ``""`` with HTTP 400 surface ``ModelRequestRejected``."""
    embed_server.script(EMBEDDER_MODEL, HttpError(400, "empty input not allowed"))
    service = SimilarityService(
        Embedder(embed_gateway, dimensions=EMBEDDING_DIMENSIONS),
        SimilaritySettings(),
    )

    with pytest.raises(ModelRequestRejected):
        await service.score_pairs(
            SimilarityRequest(texts=("", "text"), min_score=0.0),
            recorder=RecordingRecorder(),
        )


def test_grounding_metric_specs_mark_latency_informational_and_tokens_lower() -> None:
    by_name = {spec.name: spec for spec in GROUNDING_METRICS}
    assert by_name["grounding.latency_ms"].direction is Direction.INFORMATIONAL
    assert by_name["grounding.tokens_per_job"].direction is Direction.LOWER_IS_BETTER
    assert by_name["verifier.precision"].direction is Direction.HIGHER_IS_BETTER
    assert by_name["verifier.recall"].direction is Direction.HIGHER_IS_BETTER
    assert by_name["citations.validity_rate"].direction is Direction.HIGHER_IS_BETTER
    assert by_name["citations.schema_rejection_rate"].direction is Direction.LOWER_IS_BETTER
    assert by_name["similarity.pair_accuracy"].direction is Direction.HIGHER_IS_BETTER
    assert by_name["similarity.empty_element_accepted"].direction is Direction.INFORMATIONAL
