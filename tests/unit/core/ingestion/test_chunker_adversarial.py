"""Adversarial inputs for the chunker: hard cap, no lost text, determinism (plan P1-24)."""

import pytest

from qumind.core.config import ChunkingSettings
from qumind.core.ingestion.chunker import Chunk, StructureAwareChunker
from qumind.core.ingestion.parsers import Block, BlockKind, MediaType, ParsedDocument, Section
from qumind.core.ingestion.tokens import HeuristicTokenCounter

COUNTER = HeuristicTokenCounter()
SMALL = ChunkingSettings(min_tokens=10, max_tokens=64, overlap_tokens=8)
DEFAULT = ChunkingSettings()


def _chunk(document: ParsedDocument, settings: ChunkingSettings = SMALL) -> tuple[Chunk, ...]:
    return StructureAwareChunker(settings, max_chunks=10_000, counter=COUNTER).chunk(document)


def _doc(*blocks: Block, children: tuple[Section, ...] = ()) -> ParsedDocument:
    return ParsedDocument(MediaType.MARKDOWN, Section(None, 0, blocks=blocks, children=children))


def _assert_bounded(chunks: tuple[Chunk, ...], settings: ChunkingSettings) -> None:
    for chunk in chunks:
        assert chunk.token_count == COUNTER.count(chunk.text)
        assert chunk.token_count <= settings.max_tokens


def _assert_no_text_lost(source: str, chunks: tuple[Chunk, ...]) -> None:
    joined = "".join("".join(c.text.split()) for c in chunks)
    for ch in set("".join(source.split())):
        assert ch in joined


@pytest.mark.parametrize("settings", [SMALL, DEFAULT])
def test_one_huge_unbroken_string_stays_within_max_and_loses_nothing(
    settings: ChunkingSettings,
) -> None:
    text = "a1" * 20_000

    chunks = _chunk(_doc(Block(BlockKind.PARAGRAPH, text)), settings)

    _assert_bounded(chunks, settings)
    assert "".join(c.text for c in chunks) == text


def test_long_table_is_split_by_rows_within_max() -> None:
    rows = [f"| row{i} | value {i} | another cell {i} |" for i in range(500)]
    table = "\n".join(rows)

    chunks = _chunk(_doc(Block(BlockKind.TABLE, table)))

    _assert_bounded(chunks, SMALL)
    assert len(chunks) > 1
    for row in rows:
        assert any(row in c.text for c in chunks)


def test_cjk_text_without_spaces_stays_within_max() -> None:
    text = "日本語のテキストは空白なしで続きます。" * 300

    chunks = _chunk(_doc(Block(BlockKind.PARAGRAPH, text)))

    _assert_bounded(chunks, SMALL)
    _assert_no_text_lost(text, chunks)


def test_punctuation_only_input_stays_within_max() -> None:
    text = "!?.,;: " * 2000

    chunks = _chunk(_doc(Block(BlockKind.PARAGRAPH, text)))

    _assert_bounded(chunks, SMALL)


def test_emoji_and_combining_marks_stay_within_max() -> None:
    text = ("é\U0001f600" * 50 + " ") * 40

    chunks = _chunk(_doc(Block(BlockKind.PARAGRAPH, text)))

    _assert_bounded(chunks, SMALL)


def test_empty_document_has_no_chunks() -> None:
    assert _chunk(_doc()) == ()


def test_heading_only_document_has_no_chunks() -> None:
    document = _doc(children=(Section("Only a heading", 1, children=(Section("Sub", 2),)),))

    assert _chunk(document) == ()


def test_many_tiny_sections_stay_within_max_and_keep_every_heading_group() -> None:
    sections = tuple(
        Section(f"Group {i}", 1, (Block(BlockKind.PARAGRAPH, f"Body {i}."),)) for i in range(50)
    )

    chunks = _chunk(_doc(children=sections))

    _assert_bounded(chunks, SMALL)
    assert len(chunks) == 50
    assert [c.heading_trail for c in chunks] == [(f"Group {i}",) for i in range(50)]


def test_deeply_nested_headings_with_overlong_trail_stay_within_max() -> None:
    section: Section = Section(
        "leaf " * 5, 6, (Block(BlockKind.PARAGRAPH, "Sentence here. " * 100),)
    )
    for level in range(5, 0, -1):
        section = Section("heading " * 30, level, children=(section,))

    chunks = _chunk(_doc(children=(section,)))

    _assert_bounded(chunks, SMALL)
    assert chunks


def test_chunking_adversarial_input_is_deterministic() -> None:
    document = _doc(Block(BlockKind.PARAGRAPH, "日本語 " * 500 + "x" * 3000))

    assert _chunk(document) == _chunk(document)
