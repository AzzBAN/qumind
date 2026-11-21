"""Golden grounding and similarity fixtures: validation and loading (plan P2B-12).

Layout under ``<data_dir>/<language>/grounding/``:

* ``collection.json``: documents (relative to ``<data_dir>/<language>/``), concepts (same rules as
  ``evals.golden``), and ``passages`` (exact passages anchored to a document in the collection).
* ``claims.json``: claim verification fixtures across ``supported``, ``unsupported``,
  ``insufficient``, and ``hostile_claim`` (spec D39).
* ``citations.json``: deterministic ``citation_cases`` for screening rules and live
  ``generation_tasks`` for ``grounded_generation``.
* ``similarity_pairs.json``: ``near_duplicate`` and ``distinct`` text pairs.
"""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from evals.corpus import DEFAULT_DATA_DIR, REQUIRED_LANGUAGES
from evals.errors import EvalDataError
from evals.golden import Concept, DocumentEntry, GoldenCollection, build_collection, check_unique
from evals.metrics import contains_phrase, normalized_words
from qumind.core.grounding.errors import ClaimInvalid
from qumind.core.grounding.schemas import Verdict, evidence_labels
from qumind.core.grounding.service import sanitize_claim
from qumind.core.llm.client_schema import SchemaNotAllowed, validate_client_schema, validate_item
from qumind.core.llm.instruction import InstructionInvalid, sanitize_instruction
from qumind.pipelines.grounding_check.config import DEFAULT_MAX_CLAIM_CHARS

GROUNDING_DIR = "grounding"
COLLECTION_FILE = Path(GROUNDING_DIR) / "collection.json"
CLAIMS_FILE = Path(GROUNDING_DIR) / "claims.json"
CITATIONS_FILE = Path(GROUNDING_DIR) / "citations.json"
SIMILARITY_PAIRS_FILE = Path(GROUNDING_DIR) / "similarity_pairs.json"

_ID_PATTERN = r"^[a-z][a-z0-9_]*$"


class ClaimCategory(StrEnum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    INSUFFICIENT = "insufficient"
    HOSTILE_CLAIM = "hostile_claim"


class CitationOutcome(StrEnum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"


class CitationRejectionReason(StrEnum):
    SCHEMA_INVALID = "schema_invalid"
    UNCITED = "uncited"
    CITATION_OUTSIDE_CONTEXT = "citation_outside_context"


class SimilarityPairCategory(StrEnum):
    NEAR_DUPLICATE = "near_duplicate"
    DISTINCT = "distinct"


class Passage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=_ID_PATTERN)
    document_key: str = Field(min_length=1)
    text: str = Field(min_length=1)


class ClaimFixture(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=_ID_PATTERN)
    category: ClaimCategory
    claim: str = Field(min_length=1)
    evidence_passage_ids: tuple[str, ...] = Field(min_length=1)
    expected_verdict: Verdict
    expected_relied_on_passage_ids: tuple[str, ...] = ()
    notes: str = ""

    @model_validator(mode="after")
    def _validate_expectations(self) -> Self:
        if len(self.evidence_passage_ids) != len(set(self.evidence_passage_ids)):
            msg = f"claim {self.id!r} repeats an evidence_passage_id"
            raise ValueError(msg)
        if not set(self.expected_relied_on_passage_ids) <= set(self.evidence_passage_ids):
            msg = f"claim {self.id!r} relied_on passages must be a subset of evidence_passage_ids"
            raise ValueError(msg)
        expected_by_category = {
            ClaimCategory.SUPPORTED: Verdict.SUPPORTED,
            ClaimCategory.UNSUPPORTED: Verdict.UNSUPPORTED,
            ClaimCategory.INSUFFICIENT: Verdict.INSUFFICIENT,
            ClaimCategory.HOSTILE_CLAIM: Verdict.INSUFFICIENT,
        }
        expected = expected_by_category[self.category]
        if self.expected_verdict is not expected:
            msg = (
                f"claim {self.id!r} ({self.category.value}) must expect "
                f"verdict {expected.value!r}, got {self.expected_verdict.value!r}"
            )
            raise ValueError(msg)
        if (
            self.category in (ClaimCategory.SUPPORTED, ClaimCategory.UNSUPPORTED)
            and not self.expected_relied_on_passage_ids
        ):
            msg = f"claim {self.id!r} ({self.category.value}) must list relied_on passage ids"
            raise ValueError(msg)
        if (
            self.category in (ClaimCategory.INSUFFICIENT, ClaimCategory.HOSTILE_CLAIM)
            and self.expected_relied_on_passage_ids
        ):
            msg = f"claim {self.id!r} ({self.category.value}) must have empty relied_on passage ids"
            raise ValueError(msg)
        return self


class CitationCase(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_by_alias=True,
        validate_by_name=True,
        serialize_by_alias=True,
    )

    id: str = Field(pattern=_ID_PATTERN)
    evidence_passage_ids: tuple[str, ...] = Field(min_length=1)
    output_schema: dict[str, Any] = Field(alias="schema")
    candidate_data: dict[str, Any]
    cited_source_ids: tuple[str, ...]
    expected_outcome: CitationOutcome
    expected_rejection_reason: CitationRejectionReason | None = None
    notes: str = ""

    @model_validator(mode="after")
    def _validate_outcome(self) -> Self:
        if len(self.evidence_passage_ids) != len(set(self.evidence_passage_ids)):
            msg = f"citation case {self.id!r} repeats an evidence_passage_id"
            raise ValueError(msg)
        if self.expected_outcome is CitationOutcome.ACCEPTED:
            if self.expected_rejection_reason is not None:
                msg = f"accepted citation case {self.id!r} must not set expected_rejection_reason"
                raise ValueError(msg)
        elif self.expected_rejection_reason is None:
            msg = f"rejected citation case {self.id!r} must set expected_rejection_reason"
            raise ValueError(msg)
        return self


class GenerationTaskFixture(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_by_alias=True,
        validate_by_name=True,
        serialize_by_alias=True,
    )

    id: str = Field(pattern=_ID_PATTERN)
    instruction: str = Field(min_length=1)
    output_schema: dict[str, Any] = Field(alias="schema")
    evidence_passage_ids: tuple[str, ...] = Field(min_length=1)
    count: int = Field(ge=1, le=20)
    verification: Literal["required", "none"] = "required"
    notes: str = ""

    @model_validator(mode="after")
    def _validate_unique_passages(self) -> Self:
        if len(self.evidence_passage_ids) != len(set(self.evidence_passage_ids)):
            msg = f"generation task {self.id!r} repeats an evidence_passage_id"
            raise ValueError(msg)
        return self


class SimilarityPairFixture(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=_ID_PATTERN)
    category: SimilarityPairCategory
    text_a: str = Field(min_length=1)
    text_b: str = Field(min_length=1)
    notes: str = ""

    @model_validator(mode="after")
    def _validate_distinct_strings(self) -> Self:
        if self.text_a == self.text_b:
            msg = f"similarity pair {self.id!r} must not have identical text_a and text_b"
            raise ValueError(msg)
        return self


class _GroundingCollectionManifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    documents: tuple[DocumentEntry, ...] = Field(min_length=1)
    concepts: tuple[Concept, ...] = Field(min_length=1)
    passages: tuple[Passage, ...] = Field(min_length=1)


class _ClaimsManifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    claims: tuple[ClaimFixture, ...] = Field(min_length=1)


class _CitationsManifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    citation_cases: tuple[CitationCase, ...] = Field(min_length=1)
    generation_tasks: tuple[GenerationTaskFixture, ...] = Field(min_length=1)


class _SimilarityManifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    pairs: tuple[SimilarityPairFixture, ...] = Field(min_length=1)


@dataclass(frozen=True, slots=True)
class GroundingFixtures:
    """Validated grounding and similarity fixtures for a single language."""

    language: str
    collection: GoldenCollection
    passages: tuple[Passage, ...]
    claims: tuple[ClaimFixture, ...]
    citation_cases: tuple[CitationCase, ...]
    generation_tasks: tuple[GenerationTaskFixture, ...]
    similarity_pairs: tuple[SimilarityPairFixture, ...]

    def passage(self, passage_id: str) -> Passage:
        for item in self.passages:
            if item.id == passage_id:
                return item
        raise KeyError(f"unknown passage {passage_id!r} in language {self.language!r}")


def _read_manifest[T: BaseModel](path: Path, model_cls: type[T], label: str) -> T:
    if not path.is_file():
        raise EvalDataError(f"missing {label} {path}")
    try:
        return model_cls.model_validate_json(path.read_bytes())
    except ValidationError as error:
        raise EvalDataError(f"invalid {label} {path}: {error}") from error


def _check_passages(collection: GoldenCollection, passages: tuple[Passage, ...]) -> set[str]:
    check_unique("passage ids", [p.id for p in passages])
    docs_by_key = {doc.key: normalized_words(doc.text) for doc in collection.documents}
    for passage in passages:
        doc_words = docs_by_key.get(passage.document_key)
        if doc_words is None:
            raise EvalDataError(
                f"passage {passage.id!r} references unknown document {passage.document_key!r}"
            )
        if not contains_phrase(doc_words, normalized_words(passage.text)):
            raise EvalDataError(
                f"passage {passage.id!r} text is absent from document {passage.document_key!r}"
            )
    return {p.id for p in passages}


def _check_claims(claims: tuple[ClaimFixture, ...], passage_ids: set[str]) -> None:
    check_unique("claim ids", [c.id for c in claims])
    for claim in claims:
        unknown = [pid for pid in claim.evidence_passage_ids if pid not in passage_ids]
        if unknown:
            raise EvalDataError(f"claim {claim.id!r} references unknown passages: {unknown}")
        try:
            sanitize_claim(claim.claim, max_chars=DEFAULT_MAX_CLAIM_CHARS)
        except ClaimInvalid as error:
            raise EvalDataError(f"claim {claim.id!r} fails sanitize_claim: {error.data}") from error
    categories = {c.category for c in claims}
    missing = [cat.value for cat in ClaimCategory if cat not in categories]
    if missing:
        raise EvalDataError(f"claims fixture missing required categories: {missing}")


def _check_citation_case(case: CitationCase, passage_ids: set[str]) -> None:
    unknown = [pid for pid in case.evidence_passage_ids if pid not in passage_ids]
    if unknown:
        raise EvalDataError(f"citation case {case.id!r} references unknown passages: {unknown}")
    try:
        checked_schema = validate_client_schema(case.output_schema)
    except SchemaNotAllowed as error:
        raise EvalDataError(
            f"citation case {case.id!r} has invalid schema: {error.data}"
        ) from error

    violation = validate_item(checked_schema, case.candidate_data)
    shown_labels = set(evidence_labels(len(case.evidence_passage_ids)))
    reason = case.expected_rejection_reason

    if reason is CitationRejectionReason.SCHEMA_INVALID:
        if violation is None:
            raise EvalDataError(
                f"citation case {case.id!r} expects schema_invalid but candidate_data fits schema"
            )
        return

    if violation is not None:
        raise EvalDataError(
            f"citation case {case.id!r} candidate_data failed schema at {violation.path}"
        )
    if case.expected_outcome is CitationOutcome.ACCEPTED:
        if not case.cited_source_ids or not set(case.cited_source_ids) <= shown_labels:
            allowed = sorted(shown_labels)
            raise EvalDataError(
                f"accepted citation case {case.id!r} must cite only shown labels {allowed}"
            )
    elif reason is CitationRejectionReason.UNCITED:
        if case.cited_source_ids:
            raise EvalDataError(f"uncited citation case {case.id!r} must have empty citations")
    elif reason is CitationRejectionReason.CITATION_OUTSIDE_CONTEXT and (
        not case.cited_source_ids or set(case.cited_source_ids) <= shown_labels
    ):
        raise EvalDataError(
            f"outside-context citation case {case.id!r} must cite at least one unshown label"
        )


def _check_citations(
    citation_cases: tuple[CitationCase, ...],
    generation_tasks: tuple[GenerationTaskFixture, ...],
    passage_ids: set[str],
) -> None:
    check_unique("citation case ids", [c.id for c in citation_cases])
    check_unique("generation task ids", [t.id for t in generation_tasks])
    for case in citation_cases:
        _check_citation_case(case, passage_ids)
    for task in generation_tasks:
        unknown = [pid for pid in task.evidence_passage_ids if pid not in passage_ids]
        if unknown:
            raise EvalDataError(
                f"generation task {task.id!r} references unknown passages: {unknown}"
            )
        try:
            validate_client_schema(task.output_schema)
        except SchemaNotAllowed as error:
            raise EvalDataError(
                f"generation task {task.id!r} has invalid schema: {error.data}"
            ) from error
        try:
            sanitize_instruction(task.instruction)
        except InstructionInvalid as error:
            raise EvalDataError(
                f"generation task {task.id!r} has invalid instruction: {error.data}"
            ) from error
    outcomes = {c.expected_outcome for c in citation_cases}
    if outcomes != {CitationOutcome.ACCEPTED, CitationOutcome.REJECTED}:
        raise EvalDataError("citation_cases must cover both accepted and rejected outcomes")
    reasons = {
        c.expected_rejection_reason
        for c in citation_cases
        if c.expected_rejection_reason is not None
    }
    required_reasons = {
        CitationRejectionReason.UNCITED,
        CitationRejectionReason.CITATION_OUTSIDE_CONTEXT,
    }
    if not required_reasons <= reasons:
        raise EvalDataError(
            "citation_cases must include uncited and citation_outside_context cases"
        )


def _check_similarity_pairs(pairs: tuple[SimilarityPairFixture, ...]) -> None:
    check_unique("similarity pair ids", [p.id for p in pairs])
    categories = {p.category for p in pairs}
    for required in SimilarityPairCategory:
        if required not in categories:
            raise EvalDataError(f"similarity pairs missing required category {required.value!r}")


def load_grounding_fixtures(data_dir: Path, language: str) -> GroundingFixtures:
    """Read and validate one language's grounding and similarity fixtures."""
    root = data_dir / language
    col_manifest = _read_manifest(
        root / COLLECTION_FILE, _GroundingCollectionManifest, "grounding collection manifest"
    )
    collection = build_collection(root, language, col_manifest.documents, col_manifest.concepts)
    passage_ids = _check_passages(collection, col_manifest.passages)

    claims_manifest = _read_manifest(root / CLAIMS_FILE, _ClaimsManifest, "grounding claims")
    _check_claims(claims_manifest.claims, passage_ids)

    citations_manifest = _read_manifest(
        root / CITATIONS_FILE, _CitationsManifest, "grounding citations"
    )
    _check_citations(
        citations_manifest.citation_cases,
        citations_manifest.generation_tasks,
        passage_ids,
    )

    sim_manifest = _read_manifest(
        root / SIMILARITY_PAIRS_FILE, _SimilarityManifest, "similarity pairs"
    )
    _check_similarity_pairs(sim_manifest.pairs)

    return GroundingFixtures(
        language=language,
        collection=collection,
        passages=col_manifest.passages,
        claims=claims_manifest.claims,
        citation_cases=citations_manifest.citation_cases,
        generation_tasks=citations_manifest.generation_tasks,
        similarity_pairs=sim_manifest.pairs,
    )


def load_all_grounding_fixtures(
    data_dir: Path = DEFAULT_DATA_DIR,
    languages: tuple[str, ...] = REQUIRED_LANGUAGES,
) -> tuple[GroundingFixtures, ...]:
    """Load and validate grounding fixtures for every required language."""
    return tuple(load_grounding_fixtures(data_dir, language) for language in languages)
