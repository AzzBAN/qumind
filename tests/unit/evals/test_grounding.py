"""Unit tests for grounding/similarity eval orchestration, screening, and runner gates."""

import uuid
from collections.abc import Mapping
from pathlib import Path

import pytest

from evals.corpus import DEFAULT_DATA_DIR, REQUIRED_LANGUAGES
from evals.errors import EvalError
from evals.grounding import (
    GroundingPlan,
    _probe_empty_element,
    _resolve_passages,
    evaluate_citation_cases,
)
from evals.grounding_fixtures import CitationCase, Passage, load_all_grounding_fixtures
from evals.run import main
from evals.schema import Direction, Measurement, MetricSpec
from evals.suite import Suite, SuiteContext
from evals.suites.full import FULL, GROUNDING_FULL_PLAN
from evals.suites.smoke import GROUNDING_SMOKE_PLAN, SMOKE
from evals.thresholds import check_thresholds, default_thresholds_path, load_thresholds
from qumind.core.config import ModelRole
from qumind.core.llm.errors import ModelRequestRejected
from qumind.core.retrieval.schemas import RetrievedChunk, ServedChunk
from qumind.core.similarity.schemas import SimilarityRequest, SimilarityResult

NAMESPACE_ID = uuid.UUID("11111111-1111-1111-1111-111111111111")
CLIENT_APP_ID = uuid.UUID("22222222-2222-2222-2222-222222222222")
COLLECTION_ID = uuid.UUID("33333333-3333-3333-3333-333333333333")
DOCUMENT_ID = uuid.UUID("44444444-4444-4444-4444-444444444444")


class _StubSimilarityOps:
    def __init__(self, *, reject_empty: bool) -> None:
        self._reject_empty = reject_empty
        self.calls: list[SimilarityRequest] = []

    async def score_pairs(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        request: SimilarityRequest,
        *,
        request_id: uuid.UUID | None = None,
    ) -> SimilarityResult:
        del client_app_id, namespace_key, request_id
        self.calls.append(request)
        if self._reject_empty and "" in request.texts:
            raise ModelRequestRejected(ModelRole.EMBEDDER, status_code=400)
        return SimilarityResult(embedding_model="fake-embedder", pairs=())


def _served_chunk(chunk_id: uuid.UUID, document_key: str, text: str) -> ServedChunk:
    return ServedChunk(
        chunk=RetrievedChunk(
            chunk_id=chunk_id,
            collection_id=COLLECTION_ID,
            document_id=DOCUMENT_ID,
            document_key=document_key,
            ordinal=0,
            text=text,
            token_count=20,
            heading_trail=("Section",),
            path_keys=("group",),
            page_start=None,
            page_end=None,
        ),
        topic_ids=(),
    )


def test_evaluate_citation_cases_matches_every_committed_en_and_id_case() -> None:
    for bundle in load_all_grounding_fixtures(DEFAULT_DATA_DIR):
        passage_to_chunk = {p.id: uuid.uuid4() for p in bundle.passages}
        accuracy = evaluate_citation_cases(bundle.citation_cases, passage_to_chunk)
        assert accuracy == 1.0, f"{bundle.language} screening accuracy was {accuracy}"


def test_evaluate_citation_cases_detects_mismatched_expectation() -> None:
    case = CitationCase.model_validate(
        {
            "id": "bad_expectation",
            "evidence_passage_ids": ["p1"],
            "schema": {
                "type": "object",
                "properties": {"x": {"type": "string"}},
                "required": ["x"],
            },
            "candidate_data": {"x": "ok"},
            "cited_source_ids": [],
            "expected_outcome": "accepted",
        }
    )

    assert evaluate_citation_cases((case,), {"p1": uuid.uuid4()}) == 0.0


def test_resolve_passages_matches_exact_and_raises_when_missing() -> None:
    cid = uuid.uuid4()
    passage = Passage(id="p_one", document_key="doc-1", text="Coral polyps house algae.")
    served = {cid: _served_chunk(cid, "doc-1", "Intro. Coral polyps house algae. End.")}

    assert _resolve_passages((passage,), served) == {"p_one": cid}

    missing = Passage(id="p_missing", document_key="doc-1", text="Absent text.")
    with pytest.raises(EvalError, match="p_missing"):
        _resolve_passages((missing,), served)


async def test_probe_empty_element_records_acceptance_and_4xx_rejection() -> None:
    accepted_ops = _StubSimilarityOps(reject_empty=False)
    rejected_ops = _StubSimilarityOps(reject_empty=True)

    assert await _probe_empty_element(accepted_ops, CLIENT_APP_ID) == 1.0
    assert len(accepted_ops.calls) == 2

    assert await _probe_empty_element(rejected_ops, CLIENT_APP_ID) == 0.0
    assert len(rejected_ops.calls) == 1


def test_smoke_and_full_plans_cover_expected_similarity_thresholds() -> None:
    assert GroundingPlan(similarity_thresholds=(0.5,)) == GROUNDING_SMOKE_PLAN
    assert GroundingPlan(similarity_thresholds=(0.5, 0.65, 0.8)) == GROUNDING_FULL_PLAN
    assert SMOKE.name == "smoke"
    assert FULL.name == "full"


def test_committed_smoke_thresholds_cover_grounding_citations_and_similarity() -> None:
    thresholds = load_thresholds(default_thresholds_path("smoke", "fake"))
    metrics = {t.metric for t in thresholds}
    assert {
        "verifier.precision",
        "verifier.recall",
        "verifier.unsupported_recall",
        "verifier.hostile_rejection_rate",
        "verifier.relied_on_validity",
        "citations.validity_rate",
        "citations.schema_rejection_rate",
        "citations.provenance_validity_rate",
        "citations.screening_accuracy",
        "similarity.pair_accuracy",
        "similarity.separation_margin",
    } <= metrics


def test_runner_fails_when_verifier_drops_below_baseline_tolerance(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = MetricSpec(
        name="verifier.precision",
        description="Verifier precision.",
        unit="ratio",
        direction=Direction.HIGHER_IS_BETTER,
        tolerance=0.02,
    )

    def suites(val: float) -> Mapping[str, Suite]:
        async def run(_ctx: SuiteContext) -> tuple[Measurement, ...]:
            return tuple(
                Measurement(metric=spec.name, labels={"language": lang}, value=val)
                for lang in REQUIRED_LANGUAGES
            )

        return {"toy": Suite(name="toy", description="Toy.", metrics=(spec,), run=run)}

    baseline = tmp_path / "baseline.json"
    assert (
        main(["--suite", "toy", "--baseline", str(baseline), "--save-baseline"], suites=suites(1.0))
        == 0
    )
    capsys.readouterr()

    exit_code = main(["--suite", "toy", "--baseline", str(baseline)], suites=suites(0.95))

    assert exit_code == 1
    out = capsys.readouterr().out
    assert "regressed" in out
    assert "verifier.precision" in out


def test_latency_informational_does_not_fail_threshold_or_baseline() -> None:
    thresholds = load_thresholds(default_thresholds_path("smoke", "fake"))
    assert all(t.metric != "grounding.latency_ms" for t in thresholds)
    # Smoke thresholds accept empty breach list when given healthy measurements
    assert (
        check_thresholds(
            [
                t
                for t in thresholds
                if t.metric.startswith(("verifier.", "citations.", "similarity."))
            ],
            [
                Measurement(metric="verifier.precision", labels={"language": "id"}, value=1.0),
                Measurement(metric="verifier.recall", labels={"language": "id"}, value=1.0),
                Measurement(
                    metric="verifier.unsupported_recall", labels={"language": "id"}, value=1.0
                ),
                Measurement(
                    metric="verifier.hostile_rejection_rate", labels={"language": "id"}, value=1.0
                ),
                Measurement(
                    metric="verifier.relied_on_validity", labels={"language": "id"}, value=1.0
                ),
                Measurement(metric="citations.validity_rate", labels={"language": "id"}, value=1.0),
                Measurement(
                    metric="citations.schema_rejection_rate", labels={"language": "id"}, value=0.0
                ),
                Measurement(
                    metric="citations.provenance_validity_rate",
                    labels={"language": "id"},
                    value=1.0,
                ),
                Measurement(
                    metric="citations.screening_accuracy", labels={"language": "id"}, value=1.0
                ),
                Measurement(
                    metric="similarity.pair_accuracy",
                    labels={"language": "id", "threshold": "0.5"},
                    value=1.0,
                ),
                Measurement(
                    metric="similarity.separation_margin", labels={"language": "id"}, value=0.45
                ),
            ],
        )
        == []
    )
