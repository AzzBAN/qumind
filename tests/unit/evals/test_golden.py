"""Golden retrieval collections: committed data is valid; bad manifests are rejected."""

import json
from pathlib import Path
from typing import Any

import pytest

from evals.corpus import DEFAULT_DATA_DIR, REQUIRED_LANGUAGES
from evals.errors import EvalDataError
from evals.golden import load_collection, load_collections

DOC_TEXT = "# Doc\n\nAlpha beta gamma. Delta epsilon zeta. Eta theta iota.\n"
CONCEPTS = [
    {"id": "alpha", "labels": ["Alpha"], "description": "A.", "evidence": ["alpha beta"]},
    {"id": "delta", "labels": ["Delta"], "description": "D.", "evidence": ["delta epsilon"]},
    {"id": "eta", "labels": ["Eta"], "description": "E.", "evidence": ["eta theta"]},
]


def _write(tmp_path: Path, manifest: dict[str, Any], text: str = DOC_TEXT) -> Path:
    root = tmp_path / "xx"
    (root / "retrieval").mkdir(parents=True)
    (root / "doc.md").write_text(text, encoding="utf-8")
    (root / "retrieval" / "collection.json").write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path


def _manifest(**overrides: Any) -> dict[str, Any]:
    doc = {"key": "g--doc", "file": "doc.md", "group": "g", "group_order": 1}
    return {"documents": [doc], "concepts": CONCEPTS} | overrides


def test_committed_collections_load_for_every_required_language() -> None:
    collections = load_collections(DEFAULT_DATA_DIR)

    assert tuple(c.language for c in collections) == REQUIRED_LANGUAGES
    for collection in collections:
        assert len(collection.group_keys) >= 3
        assert len(collection.concepts) >= 10


def test_english_and_indonesian_label_the_same_concepts() -> None:
    en, id_ = load_collections(DEFAULT_DATA_DIR)

    assert {c.id for c in en.concepts} == {c.id for c in id_.concepts}


def test_valid_manifest_builds_upserts_with_the_group_as_path(tmp_path: Path) -> None:
    collection = load_collection(_write(tmp_path, _manifest()), "xx")

    (document,) = collection.documents
    assert document.upsert.path is not None
    assert [(s.key, s.sort_order) for s in document.upsert.path] == [("g", 1)]
    assert document.upsert.content_type == "text/markdown"
    assert collection.group_keys == ("g",)


def test_missing_manifest_is_a_data_error(tmp_path: Path) -> None:
    with pytest.raises(EvalDataError, match="missing"):
        load_collection(tmp_path, "xx")


def test_evidence_absent_from_every_document_is_rejected(tmp_path: Path) -> None:
    concepts = [
        *CONCEPTS,
        {"id": "ghost", "labels": ["G"], "description": "G.", "evidence": ["nope"]},
    ]

    with pytest.raises(EvalDataError, match="'nope'"):
        load_collection(_write(tmp_path, _manifest(concepts=concepts)), "xx")


def test_document_with_too_few_concepts_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(EvalDataError, match="carries 2 concepts"):
        load_collection(_write(tmp_path, _manifest(concepts=CONCEPTS[:2])), "xx")


def test_document_outside_the_language_directory_is_rejected(tmp_path: Path) -> None:
    doc = {"key": "g--doc", "file": "../../etc/passwd", "group": "g", "group_order": 1}

    with pytest.raises(EvalDataError, match="not a file under"):
        load_collection(_write(tmp_path, _manifest(documents=[doc])), "xx")


def test_duplicate_concept_ids_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(EvalDataError, match="duplicate concept ids"):
        load_collection(_write(tmp_path, _manifest(concepts=[*CONCEPTS, CONCEPTS[0]])), "xx")


def test_invalid_manifest_shape_is_a_data_error(tmp_path: Path) -> None:
    with pytest.raises(EvalDataError, match="invalid"):
        load_collection(_write(tmp_path, {"documents": []}), "xx")
