"""The fixed-window reference chunker is the structure-blind floor for chunking evals."""

from evals.reference_chunkers import fixed_word_windows
from qumind.core.ingestion.parsers import Block, BlockKind, MediaType, ParsedDocument, Section


def _document() -> ParsedDocument:
    return ParsedDocument(
        MediaType.MARKDOWN,
        Section(
            None,
            0,
            children=(
                Section("A", 1, (Block(BlockKind.PARAGRAPH, "one two three"),)),
                Section("B", 1, (Block(BlockKind.PARAGRAPH, "four five"),)),
            ),
        ),
    )


def test_fixed_windows_split_body_text_by_word_count_ignoring_headings() -> None:
    chunker = fixed_word_windows(words_per_chunk=2)

    assert chunker(_document()) == ["one two", "three four", "five"]


def test_fixed_windows_keep_every_word_exactly_once() -> None:
    chunker = fixed_word_windows(words_per_chunk=3)

    assert " ".join(chunker(_document())).split() == ["one", "two", "three", "four", "five"]
