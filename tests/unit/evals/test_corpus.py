"""Synthetic golden corpus: parsed with the real parsers, every required language present."""

from pathlib import Path

import pytest

from evals.chunking import SPEC_TOKEN_BOUNDS
from evals.corpus import DEFAULT_DATA_DIR, REQUIRED_LANGUAGES, load_documents
from evals.errors import EvalDataError
from evals.tokens import heuristic_token_count
from qumind.core.ingestion.parsers import Block, Section


async def test_committed_corpus_has_documents_for_every_required_language() -> None:
    documents = await load_documents(DEFAULT_DATA_DIR)

    assert {"en", "id"} <= set(REQUIRED_LANGUAGES)
    assert {document.language for document in documents} >= set(REQUIRED_LANGUAGES)


async def test_committed_corpus_includes_markdown_and_plain_text_for_indonesian() -> None:
    documents = await load_documents(DEFAULT_DATA_DIR)

    indonesian = {doc.parsed.media_type.value for doc in documents if doc.language == "id"}
    assert {"text/markdown", "text/plain"} <= indonesian


async def test_documents_load_in_a_stable_order() -> None:
    first = await load_documents(DEFAULT_DATA_DIR)
    second = await load_documents(DEFAULT_DATA_DIR)

    assert [d.name for d in first] == [d.name for d in second]
    assert [d.name for d in first] == sorted(d.name for d in first)


async def test_missing_required_language_raises(tmp_path: Path) -> None:
    documents_dir = tmp_path / "en" / "documents"
    documents_dir.mkdir(parents=True)
    (documents_dir / "a.md").write_text("# A\n\nSome text.\n", encoding="utf-8")

    with pytest.raises(EvalDataError, match="id"):
        await load_documents(tmp_path, languages=("en", "id"))


async def test_unsupported_file_suffix_raises(tmp_path: Path) -> None:
    documents_dir = tmp_path / "id" / "documents"
    documents_dir.mkdir(parents=True)
    (documents_dir / "a.docx").write_bytes(b"x")

    with pytest.raises(EvalDataError, match=r"a\.docx"):
        await load_documents(tmp_path, languages=("id",))


@pytest.mark.parametrize("language", REQUIRED_LANGUAGES)
async def test_corpus_has_a_block_larger_than_the_max_chunk_for_each_language(
    language: str,
) -> None:
    documents = await load_documents(DEFAULT_DATA_DIR)

    sizes = [
        heuristic_token_count(block.text)
        for doc in documents
        if doc.language == language
        for block in _blocks(doc.parsed.root)
    ]
    assert max(sizes) > SPEC_TOKEN_BOUNDS.max_tokens


def _blocks(section: Section) -> list[Block]:
    blocks = list(section.blocks)
    for child in section.children:
        blocks.extend(_blocks(child))
    return blocks
