"""Golden retrieval collections: synthetic documents in path groups, plus labelled concepts.

Layout: ``<data_dir>/<language>/retrieval/collection.json`` lists the collection's documents
(a file under ``<data_dir>/<language>/``, a document key, and the top-level path group it
belongs to) and its **concepts**. A concept is the gold label for retrieval and topic
metrics: an ID shared across languages, label variants and a description (used by the fake
``topic_extractor`` only), and **evidence phrases**, short exact passages of the documents
(compared as ``normalized_words``). A chunk "carries" a concept when it contains one of its
evidence phrases, which keeps the labels independent of chunk boundaries.

Loading validates the data: every evidence phrase occurs in some document, and every
document carries at least ``MIN_TOPICS`` concepts (topic extraction needs that many).
"""

from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from evals.corpus import REQUIRED_LANGUAGES
from evals.errors import EvalDataError
from evals.metrics import contains_phrase, normalized_words
from qumind.cli.harness import SUPPORTED_SUFFIXES
from qumind.core.documents.schemas import DocumentUpsert, PathSegment
from qumind.core.topics.schemas import MIN_TOPICS

MANIFEST = Path("retrieval") / "collection.json"
_KEY_PATTERN = r"^[a-z0-9][a-z0-9_-]*$"


class Concept(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    labels: tuple[str, ...] = Field(min_length=1)
    description: str = Field(min_length=1)
    evidence: tuple[str, ...] = Field(min_length=1)


class DocumentEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str = Field(min_length=1)
    file: str = Field(min_length=1)
    group: str = Field(pattern=_KEY_PATTERN)
    group_order: int = Field(ge=0)


class _Manifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    documents: tuple[DocumentEntry, ...] = Field(min_length=1)
    concepts: tuple[Concept, ...] = Field(min_length=1)


@dataclass(frozen=True, slots=True)
class GoldenDocument:
    key: str
    group: str
    text: str
    upsert: DocumentUpsert


@dataclass(frozen=True, slots=True)
class GoldenCollection:
    language: str
    documents: tuple[GoldenDocument, ...]
    concepts: tuple[Concept, ...]

    @property
    def group_keys(self) -> tuple[str, ...]:
        """Top-level path groups in path order."""
        return tuple(dict.fromkeys(doc.group for doc in self.documents))


def _read_manifest(path: Path) -> _Manifest:
    if not path.is_file():
        raise EvalDataError(f"missing golden retrieval manifest {path}")
    try:
        return _Manifest.model_validate_json(path.read_bytes())
    except ValidationError as error:
        raise EvalDataError(f"invalid golden retrieval manifest {path}: {error}") from error


def _read_document(root: Path, entry: DocumentEntry) -> GoldenDocument:
    path = (root / entry.file).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise EvalDataError(f"golden document {entry.file!r} is not a file under {root}")
    content_type = SUPPORTED_SUFFIXES.get(path.suffix.lower())
    if content_type is None:
        raise EvalDataError(f"unsupported golden document type {entry.file!r}")
    text = path.read_text(encoding="utf-8")
    segment = PathSegment(key=entry.group, sort_order=entry.group_order)
    upsert = DocumentUpsert(content=text, path=[segment], content_type=content_type)
    return GoldenDocument(key=entry.key, group=entry.group, text=text, upsert=upsert)


def check_unique(kind: str, values: list[str]) -> None:
    repeated = sorted({value for value in values if values.count(value) > 1})
    if repeated:
        raise EvalDataError(f"duplicate {kind}: {repeated}")


def _check_groups(entries: tuple[DocumentEntry, ...]) -> None:
    orders: dict[str, int] = {}
    for entry in entries:
        if orders.setdefault(entry.group, entry.group_order) != entry.group_order:
            raise EvalDataError(f"group {entry.group!r} has more than one group_order")
    if [e.group_order for e in entries] != sorted(e.group_order for e in entries):
        raise EvalDataError("documents must be listed in group order")


def _check_evidence(collection: GoldenCollection) -> None:
    document_words = [normalized_words(doc.text) for doc in collection.documents]
    per_document = [0] * len(collection.documents)
    for concept in collection.concepts:
        found_in: set[int] = set()
        for phrase in concept.evidence:
            hits = {
                i
                for i, words in enumerate(document_words)
                if contains_phrase(words, normalized_words(phrase))
            }
            if not hits:
                raise EvalDataError(f"evidence {phrase!r} of {concept.id!r} is in no document")
            found_in |= hits
        for index in found_in:
            per_document[index] += 1
    for doc, count in zip(collection.documents, per_document, strict=True):
        if count < MIN_TOPICS:
            raise EvalDataError(f"document {doc.key!r} carries {count} concepts (< {MIN_TOPICS})")


def build_collection(
    root: Path,
    language: str,
    documents: tuple[DocumentEntry, ...],
    concepts: tuple[Concept, ...],
) -> GoldenCollection:
    """Build and validate a ``GoldenCollection`` from parsed entries under ``root``."""
    check_unique("document keys", [entry.key for entry in documents])
    check_unique("concept ids", [concept.id for concept in concepts])
    _check_groups(documents)
    collection = GoldenCollection(
        language=language,
        documents=tuple(_read_document(root, entry) for entry in documents),
        concepts=concepts,
    )
    _check_evidence(collection)
    return collection


def load_collection(data_dir: Path, language: str) -> GoldenCollection:
    """Read and validate one language's golden collection (blocking file I/O)."""
    root = data_dir / language
    manifest = _read_manifest(root / MANIFEST)
    return build_collection(root, language, manifest.documents, manifest.concepts)


def load_collections(
    data_dir: Path, languages: tuple[str, ...] = REQUIRED_LANGUAGES
) -> tuple[GoldenCollection, ...]:
    return tuple(load_collection(data_dir, language) for language in languages)
