"""Chunking metrics are chunker-agnostic: they align chunk text back to the parsed tree."""

from collections.abc import Sequence

import pytest

from evals.chunking import (
    CHUNKING_METRICS,
    TokenBounds,
    align_chunk,
    index_source,
    measure_chunking,
)
from qumind.core.ingestion.parsers import Block, BlockKind, MediaType, ParsedDocument, Section


def _words(prefix: str, count: int) -> str:
    return " ".join(f"{prefix}{i}" for i in range(count))


ALPHA_ONE = _words("alpha", 6)
ALPHA_TWO = _words("amber", 6)
ALPHA_SUB = _words("apple", 6)
BETA = _words("beta", 6)
ALL_BLOCKS = (ALPHA_ONE, ALPHA_TWO, ALPHA_SUB, BETA)
TOTAL_WORDS = 24
BOUNDS = TokenBounds(min_tokens=3, max_tokens=8)


def _paragraph(text: str) -> Block:
    return Block(BlockKind.PARAGRAPH, text)


DOCUMENT = ParsedDocument(
    MediaType.MARKDOWN,
    Section(
        heading=None,
        level=0,
        children=(
            Section(
                heading="Alpha",
                level=1,
                blocks=(_paragraph(ALPHA_ONE), _paragraph(ALPHA_TWO)),
                children=(Section("Alpha sub", 2, (_paragraph(ALPHA_SUB),)),),
            ),
            Section("Beta", 1, (_paragraph(BETA),)),
        ),
    ),
)


def _word_count(text: str) -> int:
    return len(text.split())


def _measure(chunks: Sequence[str], bounds: TokenBounds = BOUNDS) -> dict[str, float]:
    def chunker(_document: ParsedDocument) -> Sequence[str]:
        return chunks

    result = measure_chunking([DOCUMENT], chunker, count_tokens=_word_count, bounds=bounds)
    return dict(result.values())


def test_one_chunk_per_block_respects_every_boundary_and_covers_all_text() -> None:
    values = _measure(ALL_BLOCKS)

    assert values["chunking.top_level_boundary_respect"] == 1.0
    assert values["chunking.section_boundary_respect"] == 1.0
    assert values["chunking.source_coverage"] == 1.0
    assert values["chunking.duplicate_rate"] == 0.0
    assert values["chunking.unattributed_rate"] == 0.0
    assert values["chunking.token_overhead"] == 1.0


def test_token_size_distribution_known_values() -> None:
    beta_head = " ".join(BETA.split()[:2])
    values = _measure((ALPHA_ONE, f"{ALPHA_TWO} {ALPHA_SUB}", beta_head))  # 6, 12, 2 words

    assert values["chunking.chunk_count"] == 3.0
    assert values["chunking.tokens_mean"] == pytest.approx(20 / 3, abs=1e-4)
    assert values["chunking.tokens_p10"] == 2.0
    assert values["chunking.tokens_p50"] == 6.0
    assert values["chunking.tokens_p90"] == 12.0
    assert values["chunking.tokens_max"] == 12.0
    assert values["chunking.over_max_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert values["chunking.under_min_rate"] == pytest.approx(1 / 3, abs=1e-4)


def test_chunk_spanning_two_top_level_sections_breaks_top_level_respect() -> None:
    values = _measure((ALPHA_ONE, ALPHA_TWO, f"{ALPHA_SUB}\n\n{BETA}"))

    assert values["chunking.top_level_boundary_respect"] == pytest.approx(2 / 3, abs=1e-4)


def test_chunk_spanning_subsections_keeps_top_level_but_breaks_section_respect() -> None:
    values = _measure((ALPHA_ONE, f"{ALPHA_TWO} {ALPHA_SUB}", BETA))

    assert values["chunking.top_level_boundary_respect"] == 1.0
    assert values["chunking.section_boundary_respect"] == pytest.approx(2 / 3, abs=1e-4)


def test_heading_trail_prefix_does_not_count_as_crossing_or_lost_text() -> None:
    chunks = (
        f"Alpha\n\n{ALPHA_ONE}",
        f"Alpha\n\n{ALPHA_TWO}",
        f"Alpha > Alpha sub\n\n{ALPHA_SUB}",
        f"Beta\n\n{BETA}",
    )

    values = _measure(chunks)

    assert values["chunking.top_level_boundary_respect"] == 1.0
    assert values["chunking.section_boundary_respect"] == 1.0
    assert values["chunking.source_coverage"] == 1.0
    assert values["chunking.token_overhead"] > 1.0


def test_dropped_section_lowers_source_coverage() -> None:
    values = _measure((ALPHA_ONE, ALPHA_TWO, ALPHA_SUB))

    assert values["chunking.source_coverage"] == pytest.approx(18 / TOTAL_WORDS, abs=1e-4)
    assert values["chunking.token_overhead"] == pytest.approx(18 / TOTAL_WORDS, abs=1e-4)


def test_repeated_chunks_count_as_duplicates() -> None:
    values = _measure(ALL_BLOCKS + ALL_BLOCKS)

    assert values["chunking.duplicate_rate"] == 0.5


def test_small_overlap_between_neighbours_is_not_a_duplicate() -> None:
    alpha_words = ALPHA_ONE.split()
    chunks = (" ".join(alpha_words[:4]), " ".join(alpha_words[2:]), ALPHA_TWO, ALPHA_SUB, BETA)

    values = _measure(chunks)

    assert values["chunking.duplicate_rate"] == 0.0


def test_chunk_shorter_than_shingle_is_still_attributed() -> None:
    alpha_words = ALPHA_ONE.split()
    chunks = (" ".join(alpha_words[:2]), " ".join(alpha_words[2:]), ALPHA_TWO, ALPHA_SUB, BETA)

    values = _measure(chunks)

    assert values["chunking.unattributed_rate"] == 0.0
    assert values["chunking.source_coverage"] == 1.0


def test_text_not_in_source_is_unattributed() -> None:
    values = _measure((*ALL_BLOCKS, "completely invented words appear here"))

    assert values["chunking.unattributed_rate"] == pytest.approx(1 / 5, abs=1e-4)


def test_undersized_tail_of_a_split_section_is_flagged_but_a_small_section_is_not() -> None:
    small_section_doc = ParsedDocument(
        MediaType.MARKDOWN,
        Section(
            None,
            0,
            children=(
                Section("Long", 1, (_paragraph(_words("long", 10)),)),
                Section("Small", 1, (_paragraph(_words("small", 2)),)),
            ),
        ),
    )
    long_words = _words("long", 10).split()

    def chunker(_document: ParsedDocument) -> Sequence[str]:
        return (" ".join(long_words[:8]), " ".join(long_words[8:]), _words("small", 2))

    result = measure_chunking([small_section_doc], chunker, count_tokens=_word_count, bounds=BOUNDS)
    values = dict(result.values())

    assert values["chunking.under_min_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert values["chunking.undersized_split_rate"] == pytest.approx(1 / 3, abs=1e-4)


def test_no_chunks_yields_zero_coverage_without_errors() -> None:
    values = _measure(())

    assert values["chunking.chunk_count"] == 0.0
    assert values["chunking.source_coverage"] == 0.0
    assert values["chunking.tokens_max"] == 0.0


def test_metrics_pool_across_documents() -> None:
    def chunker(document: ParsedDocument) -> Sequence[str]:
        return [block.text for block in _all_blocks(document.root)]

    result = measure_chunking(
        [DOCUMENT, DOCUMENT], chunker, count_tokens=_word_count, bounds=BOUNDS
    )
    values = dict(result.values())

    assert values["chunking.document_count"] == 2.0
    assert values["chunking.chunk_count"] == 8.0
    assert values["chunking.duplicate_rate"] == 0.5  # the second copy repeats the first


def test_alignment_reports_groups_and_sections_of_matched_words() -> None:
    index = index_source(DOCUMENT)

    alignment = align_chunk(index, f"{ALPHA_SUB} {BETA}")

    assert len(alignment.groups) == 2
    assert len(alignment.sections) == 2
    assert len(alignment.covered) == 12


def test_every_declared_metric_has_a_value_and_vice_versa() -> None:
    values = _measure(ALL_BLOCKS)

    assert set(values) == {spec.name for spec in CHUNKING_METRICS}


def _all_blocks(section: Section) -> list[Block]:
    blocks = list(section.blocks)
    for child in section.children:
        blocks.extend(_all_blocks(child))
    return blocks
