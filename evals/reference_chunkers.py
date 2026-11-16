"""Reference chunkers: fixed points to compare real chunkers against, never used in indexing.

``fixed_word_windows`` is the structure-blind floor: body text in document order, headings
dropped, cut every N whitespace words with no overlap. A structure-aware chunker (P1-24)
should match its coverage and beat it on boundary respect and undersized splits.
"""

from collections.abc import Iterator

from evals.chunking import Chunker
from qumind.core.ingestion.parsers import ParsedDocument, Section

DEFAULT_WORDS_PER_CHUNK = 360  # ~500-750 heuristic tokens for English and Indonesian prose


def _block_texts(section: Section) -> Iterator[str]:
    for block in section.blocks:
        yield block.text
    for child in section.children:
        yield from _block_texts(child)


def fixed_word_windows(words_per_chunk: int = DEFAULT_WORDS_PER_CHUNK) -> Chunker:
    if words_per_chunk < 1:
        raise ValueError("words_per_chunk must be at least 1")

    def chunk(document: ParsedDocument, /) -> list[str]:
        words = [word for text in _block_texts(document.root) for word in text.split()]
        return [
            " ".join(words[start : start + words_per_chunk])
            for start in range(0, len(words), words_per_chunk)
        ]

    return chunk
