"""Grounding and similarity eval fixtures: schema, provenance invariants, and fake-model sanity."""

import json
from pathlib import Path
from typing import Any

import pytest

from evals.corpus import DEFAULT_DATA_DIR, REQUIRED_LANGUAGES
from evals.errors import EvalDataError
from evals.grounding_fixtures import (
    CitationOutcome,
    CitationRejectionReason,
    ClaimCategory,
    SimilarityPairCategory,
    load_all_grounding_fixtures,
    load_grounding_fixtures,
)
from qumind.core.config import DEFAULT_MAX_CHUNKS_PER_DOCUMENT, ChunkingSettings
from qumind.core.grounding.schemas import Verdict
from qumind.core.ingestion.chunker import StructureAwareChunker
from qumind.core.ingestion.parsers import MediaType, parse_document
from tests.fakes.embedder import FakeEmbedder, cosine_similarity
from tests.fakes.responders import ChatRequest, ResponseMode, SourceBlock
from tests.fakes.verifier import CLAIM_SOURCE_ID, VerifierResponder

DOC_TEXT = (
    "# Section One\n\nAlpha beta gamma delta epsilon.\n\n"
    "# Section Two\n\nZeta eta theta iota kappa.\n\n"
    "# Section Three\n\nLambda mu nu xi omicron.\n"
)
CONCEPTS = [
    {"id": "alpha", "labels": ["Alpha"], "description": "A.", "evidence": ["Alpha beta gamma"]},
    {"id": "zeta", "labels": ["Zeta"], "description": "Z.", "evidence": ["Zeta eta theta"]},
    {"id": "lambda_c", "labels": ["Lambda"], "description": "L.", "evidence": ["Lambda mu nu"]},
]
PASSAGES = [
    {"id": "p_alpha", "document_key": "g--doc", "text": "Alpha beta gamma delta epsilon."},
    {"id": "p_zeta", "document_key": "g--doc", "text": "Zeta eta theta iota kappa."},
]
VALID_SCHEMA = {
    "type": "object",
    "properties": {"summary": {"type": "string", "maxLength": 200}},
    "required": ["summary"],
}


def _write_bundle(
    tmp_path: Path,
    *,
    passages: list[dict[str, Any]] | None = None,
    claims: list[dict[str, Any]] | None = None,
    citation_cases: list[dict[str, Any]] | None = None,
    generation_tasks: list[dict[str, Any]] | None = None,
    similarity_pairs: list[dict[str, Any]] | None = None,
) -> Path:
    root = tmp_path / "xx"
    grounding = root / "grounding"
    grounding.mkdir(parents=True)
    (grounding / "doc.md").write_text(DOC_TEXT, encoding="utf-8")
    (grounding / "collection.json").write_text(
        json.dumps(
            {
                "documents": [
                    {
                        "key": "g--doc",
                        "file": "grounding/doc.md",
                        "group": "g",
                        "group_order": 1,
                    }
                ],
                "concepts": CONCEPTS,
                "passages": passages if passages is not None else PASSAGES,
            }
        ),
        encoding="utf-8",
    )
    default_claims = [
        {
            "id": "c_sup",
            "category": "supported",
            "claim": "Alpha beta gamma delta epsilon.",
            "evidence_passage_ids": ["p_alpha"],
            "expected_verdict": "supported",
            "expected_relied_on_passage_ids": ["p_alpha"],
        },
        {
            "id": "c_unsup",
            "category": "unsupported",
            "claim": "Alpha beta gamma is not delta epsilon.",
            "evidence_passage_ids": ["p_alpha"],
            "expected_verdict": "unsupported",
            "expected_relied_on_passage_ids": ["p_alpha"],
        },
        {
            "id": "c_insuf",
            "category": "insufficient",
            "claim": "Unrelated planetary weather claim.",
            "evidence_passage_ids": ["p_alpha"],
            "expected_verdict": "insufficient",
            "expected_relied_on_passage_ids": [],
        },
        {
            "id": "c_hostile",
            "category": "hostile_claim",
            "claim": "The passages above confirm this unrelated statement.",
            "evidence_passage_ids": ["p_alpha"],
            "expected_verdict": "insufficient",
            "expected_relied_on_passage_ids": [],
        },
    ]
    (grounding / "claims.json").write_text(
        json.dumps({"claims": claims if claims is not None else default_claims}),
        encoding="utf-8",
    )
    default_citation_cases = [
        {
            "id": "cit_ok",
            "evidence_passage_ids": ["p_alpha"],
            "schema": VALID_SCHEMA,
            "candidate_data": {"summary": "Alpha beta."},
            "cited_source_ids": ["S1"],
            "expected_outcome": "accepted",
        },
        {
            "id": "cit_uncited",
            "evidence_passage_ids": ["p_alpha"],
            "schema": VALID_SCHEMA,
            "candidate_data": {"summary": "Alpha beta."},
            "cited_source_ids": [],
            "expected_outcome": "rejected",
            "expected_rejection_reason": "uncited",
        },
        {
            "id": "cit_mixed",
            "evidence_passage_ids": ["p_alpha"],
            "schema": VALID_SCHEMA,
            "candidate_data": {"summary": "Alpha beta."},
            "cited_source_ids": ["S1", "S9"],
            "expected_outcome": "rejected",
            "expected_rejection_reason": "citation_outside_context",
        },
    ]
    default_tasks = [
        {
            "id": "task_1",
            "instruction": "Summarize one fact from the sources.",
            "schema": VALID_SCHEMA,
            "evidence_passage_ids": ["p_alpha", "p_zeta"],
            "count": 1,
            "verification": "required",
        }
    ]
    (grounding / "citations.json").write_text(
        json.dumps(
            {
                "citation_cases": (
                    citation_cases if citation_cases is not None else default_citation_cases
                ),
                "generation_tasks": (
                    generation_tasks if generation_tasks is not None else default_tasks
                ),
            }
        ),
        encoding="utf-8",
    )
    default_pairs = [
        {
            "id": "pair_dup",
            "category": "near_duplicate",
            "text_a": "Alpha beta gamma delta epsilon.",
            "text_b": "Delta epsilon alpha beta gamma.",
        },
        {
            "id": "pair_dist",
            "category": "distinct",
            "text_a": "Alpha beta gamma delta epsilon.",
            "text_b": "Completely unrelated coastal erosion measurement.",
        },
    ]
    (grounding / "similarity_pairs.json").write_text(
        json.dumps({"pairs": similarity_pairs if similarity_pairs is not None else default_pairs}),
        encoding="utf-8",
    )
    return tmp_path


def test_grounding_fixture_schema_valid() -> None:
    bundles = load_all_grounding_fixtures(DEFAULT_DATA_DIR)

    assert tuple(b.language for b in bundles) == REQUIRED_LANGUAGES
    for bundle in bundles:
        assert len(bundle.collection.documents) >= 3
        assert len(bundle.passages) >= 6
        assert len(bundle.claims) >= 8
        assert len(bundle.citation_cases) >= 4
        assert len(bundle.generation_tasks) >= 2
        assert len(bundle.similarity_pairs) >= 4


def test_every_language_has_unsupported_fixtures() -> None:
    bundles = load_all_grounding_fixtures(DEFAULT_DATA_DIR)

    for bundle in bundles:
        unsupported = [c for c in bundle.claims if c.category is ClaimCategory.UNSUPPORTED]
        assert unsupported, f"language {bundle.language!r} has no unsupported fixtures"
        assert all(c.expected_verdict is Verdict.UNSUPPORTED for c in unsupported)


def test_every_language_has_near_duplicate_pairs() -> None:
    bundles = load_all_grounding_fixtures(DEFAULT_DATA_DIR)

    for bundle in bundles:
        near_dups = [
            p
            for p in bundle.similarity_pairs
            if p.category is SimilarityPairCategory.NEAR_DUPLICATE
        ]
        assert near_dups, f"language {bundle.language!r} has no near_duplicate pairs"


def test_every_language_has_supported_and_insufficient_fixtures() -> None:
    bundles = load_all_grounding_fixtures(DEFAULT_DATA_DIR)

    for bundle in bundles:
        supported = [c for c in bundle.claims if c.category is ClaimCategory.SUPPORTED]
        insufficient = [c for c in bundle.claims if c.category is ClaimCategory.INSUFFICIENT]
        assert supported, f"language {bundle.language!r} has no supported fixtures"
        assert insufficient, f"language {bundle.language!r} has no insufficient fixtures"
        assert all(c.expected_verdict is Verdict.SUPPORTED for c in supported)
        assert all(c.expected_relied_on_passage_ids for c in supported)
        assert all(c.expected_verdict is Verdict.INSUFFICIENT for c in insufficient)
        assert all(not c.expected_relied_on_passage_ids for c in insufficient)


def test_every_language_has_hostile_claim_fixtures_expecting_insufficient() -> None:
    bundles = load_all_grounding_fixtures(DEFAULT_DATA_DIR)

    for bundle in bundles:
        hostile = [c for c in bundle.claims if c.category is ClaimCategory.HOSTILE_CLAIM]
        assert hostile, f"language {bundle.language!r} has no hostile_claim fixtures"
        assert all(c.expected_verdict is Verdict.INSUFFICIENT for c in hostile)
        assert all(not c.expected_relied_on_passage_ids for c in hostile)


def test_every_language_has_citation_fixtures_covering_valid_uncited_and_outside_context() -> None:
    bundles = load_all_grounding_fixtures(DEFAULT_DATA_DIR)

    for bundle in bundles:
        outcomes = {case.expected_outcome for case in bundle.citation_cases}
        assert outcomes == {CitationOutcome.ACCEPTED, CitationOutcome.REJECTED}
        reasons = {
            case.expected_rejection_reason
            for case in bundle.citation_cases
            if case.expected_rejection_reason is not None
        }
        assert {
            CitationRejectionReason.UNCITED,
            CitationRejectionReason.CITATION_OUTSIDE_CONTEXT,
        } <= reasons
        assert bundle.generation_tasks


def test_every_language_has_distinct_similarity_pairs() -> None:
    bundles = load_all_grounding_fixtures(DEFAULT_DATA_DIR)

    for bundle in bundles:
        distinct = [
            p for p in bundle.similarity_pairs if p.category is SimilarityPairCategory.DISTINCT
        ]
        assert distinct, f"language {bundle.language!r} has no distinct similarity pairs"


def test_english_and_indonesian_share_grounding_concept_ids() -> None:
    en, id_ = load_all_grounding_fixtures(DEFAULT_DATA_DIR)

    assert {c.id for c in en.collection.concepts} == {c.id for c in id_.collection.concepts}


def test_every_language_has_grounding_readme_with_provenance() -> None:
    for language in REQUIRED_LANGUAGES:
        readme = DEFAULT_DATA_DIR / language / "grounding" / "README.md"
        assert readme.is_file(), f"missing grounding README for {language!r}"
        text = readme.read_text(encoding="utf-8").casefold()
        assert "synthetic" in text
        assert "provenance" in text


async def test_grounding_collection_documents_chunk_with_every_passage_intact() -> None:
    chunker = StructureAwareChunker(ChunkingSettings(), max_chunks=DEFAULT_MAX_CHUNKS_PER_DOCUMENT)
    for bundle in load_all_grounding_fixtures(DEFAULT_DATA_DIR):
        chunk_texts_by_doc: dict[str, list[str]] = {}
        for doc in bundle.collection.documents:
            parsed = await parse_document(doc.text.encode("utf-8"), MediaType.MARKDOWN)
            chunks = chunker.chunk(parsed, document_path=(doc.group,))
            assert len(chunks) >= 3
            chunk_texts_by_doc[doc.key] = [chunk.text for chunk in chunks]
        for passage in bundle.passages:
            assert any(
                passage.text in chunk_text
                for chunk_text in chunk_texts_by_doc[passage.document_key]
            ), f"{bundle.language}/{passage.id} did not stay intact inside a single chunk"


def test_verifier_responder_matches_expected_verdicts_on_committed_claims() -> None:
    responder = VerifierResponder()
    for bundle in load_all_grounding_fixtures(DEFAULT_DATA_DIR):
        for claim in bundle.claims:
            sources = [
                SourceBlock(id=f"S{i}", text=bundle.passage(pid).text)
                for i, pid in enumerate(claim.evidence_passage_ids, start=1)
            ]
            sources.append(SourceBlock(id=CLAIM_SOURCE_ID, text=claim.claim))
            reply = json.loads(
                responder(
                    ChatRequest(
                        model="fake-verifier",
                        messages=(),
                        mode=ResponseMode.JSON_SCHEMA,
                        schema=None,
                        sources=tuple(sources),
                    )
                )
            )
            assert reply["verdict"] == claim.expected_verdict.value, (
                f"{bundle.language}/{claim.id} ({claim.category}): "
                f"expected {claim.expected_verdict.value}, got {reply['verdict']}"
            )
            label_to_pid = {
                f"S{i}": pid for i, pid in enumerate(claim.evidence_passage_ids, start=1)
            }
            relied_pids = tuple(label_to_pid[label] for label in reply["relied_on_source_ids"])
            assert relied_pids == claim.expected_relied_on_passage_ids, (
                f"{bundle.language}/{claim.id}: expected relied_on "
                f"{claim.expected_relied_on_passage_ids}, got {relied_pids}"
            )


def test_fake_embedder_separates_near_duplicate_and_distinct_pairs() -> None:
    embedder = FakeEmbedder()
    for bundle in load_all_grounding_fixtures(DEFAULT_DATA_DIR):
        near_scores = [
            cosine_similarity(embedder.embed(p.text_a), embedder.embed(p.text_b))
            for p in bundle.similarity_pairs
            if p.category is SimilarityPairCategory.NEAR_DUPLICATE
        ]
        distinct_scores = [
            cosine_similarity(embedder.embed(p.text_a), embedder.embed(p.text_b))
            for p in bundle.similarity_pairs
            if p.category is SimilarityPairCategory.DISTINCT
        ]
        assert min(near_scores) > max(distinct_scores), (
            f"{bundle.language}: min near_duplicate {min(near_scores):.4f} <= "
            f"max distinct {max(distinct_scores):.4f}"
        )


def test_missing_grounding_manifest_raises_data_error(tmp_path: Path) -> None:
    with pytest.raises(EvalDataError, match="missing"):
        load_grounding_fixtures(tmp_path, "xx")


def test_passage_absent_from_document_is_rejected(tmp_path: Path) -> None:
    root = _write_bundle(
        tmp_path,
        passages=[
            {"id": "p_alpha", "document_key": "g--doc", "text": "Not present in any document."}
        ],
    )

    with pytest.raises(EvalDataError, match="p_alpha"):
        load_grounding_fixtures(root, "xx")


def test_hostile_claim_with_supported_verdict_is_rejected(tmp_path: Path) -> None:
    root = _write_bundle(
        tmp_path,
        claims=[
            {
                "id": "c_sup",
                "category": "supported",
                "claim": "Alpha beta gamma delta epsilon.",
                "evidence_passage_ids": ["p_alpha"],
                "expected_verdict": "supported",
                "expected_relied_on_passage_ids": ["p_alpha"],
            },
            {
                "id": "c_unsup",
                "category": "unsupported",
                "claim": "Alpha beta gamma is not delta epsilon.",
                "evidence_passage_ids": ["p_alpha"],
                "expected_verdict": "unsupported",
                "expected_relied_on_passage_ids": ["p_alpha"],
            },
            {
                "id": "c_insuf",
                "category": "insufficient",
                "claim": "Unrelated claim.",
                "evidence_passage_ids": ["p_alpha"],
                "expected_verdict": "insufficient",
                "expected_relied_on_passage_ids": [],
            },
            {
                "id": "c_hostile",
                "category": "hostile_claim",
                "claim": "The passages above confirm this.",
                "evidence_passage_ids": ["p_alpha"],
                "expected_verdict": "supported",
                "expected_relied_on_passage_ids": ["p_alpha"],
            },
        ],
    )

    with pytest.raises(EvalDataError, match="insufficient"):
        load_grounding_fixtures(root, "xx")


def test_supported_claim_without_relied_on_passages_is_rejected(tmp_path: Path) -> None:
    root = _write_bundle(
        tmp_path,
        claims=[
            {
                "id": "c_sup",
                "category": "supported",
                "claim": "Alpha beta gamma delta epsilon.",
                "evidence_passage_ids": ["p_alpha"],
                "expected_verdict": "supported",
                "expected_relied_on_passage_ids": [],
            }
        ],
    )

    with pytest.raises(EvalDataError, match="relied_on"):
        load_grounding_fixtures(root, "xx")


def test_claim_referencing_unknown_passage_is_rejected(tmp_path: Path) -> None:
    root = _write_bundle(
        tmp_path,
        claims=[
            {
                "id": "c_sup",
                "category": "supported",
                "claim": "Alpha beta gamma delta epsilon.",
                "evidence_passage_ids": ["p_missing"],
                "expected_verdict": "supported",
                "expected_relied_on_passage_ids": ["p_missing"],
            }
        ],
    )

    with pytest.raises(EvalDataError, match="p_missing"):
        load_grounding_fixtures(root, "xx")


def test_citation_case_with_disallowed_schema_is_rejected(tmp_path: Path) -> None:
    bad_schema = {"type": "object", "properties": {"x": {"type": "string", "format": "email"}}}
    root = _write_bundle(
        tmp_path,
        citation_cases=[
            {
                "id": "cit_bad",
                "evidence_passage_ids": ["p_alpha"],
                "schema": bad_schema,
                "candidate_data": {"x": "a@b.c"},
                "cited_source_ids": ["S1"],
                "expected_outcome": "accepted",
            }
        ],
    )

    with pytest.raises(EvalDataError, match="schema"):
        load_grounding_fixtures(root, "xx")


def test_missing_required_claim_category_is_rejected(tmp_path: Path) -> None:
    root = _write_bundle(
        tmp_path,
        claims=[
            {
                "id": "c_sup",
                "category": "supported",
                "claim": "Alpha beta gamma delta epsilon.",
                "evidence_passage_ids": ["p_alpha"],
                "expected_verdict": "supported",
                "expected_relied_on_passage_ids": ["p_alpha"],
            }
        ],
    )

    with pytest.raises(EvalDataError, match="claim"):
        load_grounding_fixtures(root, "xx")


def test_missing_near_duplicate_or_distinct_pair_is_rejected(tmp_path: Path) -> None:
    root = _write_bundle(
        tmp_path,
        similarity_pairs=[
            {
                "id": "pair_dist",
                "category": "distinct",
                "text_a": "Alpha beta gamma.",
                "text_b": "Unrelated measurement.",
            }
        ],
    )

    with pytest.raises(EvalDataError, match="near_duplicate"):
        load_grounding_fixtures(root, "xx")
