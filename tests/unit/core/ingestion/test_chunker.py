"""Structure-aware chunker (spec §6.5 step 2, plan P1-24): headings, then paragraphs."""

import itertools
import re

import pytest

from qumind.core.config import ChunkingSettings
from qumind.core.ingestion.chunker import Chunk, StructureAwareChunker
from qumind.core.ingestion.errors import TooManyChunks
from qumind.core.ingestion.parsers import Block, BlockKind, MediaType, ParsedDocument, Section
from qumind.core.ingestion.tokens import HeuristicTokenCounter

COUNTER = HeuristicTokenCounter()
SETTINGS = ChunkingSettings()
MAX_CHUNKS = 100
_WORD = re.compile(r"\w+")


def _chunker(
    settings: ChunkingSettings = SETTINGS, *, max_chunks: int = MAX_CHUNKS
) -> StructureAwareChunker:
    return StructureAwareChunker(settings, max_chunks=max_chunks, counter=COUNTER)


def _sentences(marker: str, count: int, *, start: int = 0) -> str:
    return " ".join(
        f"The {marker} note number {i} records one more distinct detail about it."
        for i in range(start, start + count)
    )


def _paragraph(text: str, page: int | None = None) -> Block:
    return Block(BlockKind.PARAGRAPH, text, page=page)


def _markdown(*children: Section, blocks: tuple[Block, ...] = ()) -> ParsedDocument:
    return ParsedDocument(MediaType.MARKDOWN, Section(None, 0, blocks=blocks, children=children))


def _text(*paragraphs: str) -> ParsedDocument:
    blocks = tuple(_paragraph(p) for p in paragraphs)
    return ParsedDocument(MediaType.TEXT, Section(None, 0, blocks=blocks))


def _words(text: str) -> list[str]:
    return [word.casefold() for word in _WORD.findall(text)]


def _shared_boundary(previous: str, following: str) -> str:
    """The longest suffix of ``previous`` that ``following`` starts with."""
    for start in range(len(previous)):
        suffix = previous[start:]
        if following.startswith(suffix):
            return suffix
    return ""


def test_chunks_never_cross_top_level_headings() -> None:
    # Arrange: three tiny top-level sections (they would fit one chunk together), a preamble,
    # and one large section that must split.
    document = _markdown(
        Section("Alpha", 1, (_paragraph(_sentences("alpha", 3)),)),
        Section("Beta", 1, (_paragraph(_sentences("beta", 2)),)),
        Section(
            "Gamma",
            1,
            tuple(_paragraph(_sentences("gamma", 8, start=8 * i)) for i in range(8)),
        ),
        Section("Delta", 1, (_paragraph(_sentences("delta", 2)),)),
        blocks=(_paragraph(_sentences("preamble", 2)),),
    )
    markers = {"preamble", "alpha", "beta", "gamma", "delta"}

    # Act
    chunks = _chunker().chunk(document)

    # Assert
    groups = [markers & set(_words(chunk.text)) for chunk in chunks]
    assert all(len(group) == 1 for group in groups)
    assert [next(iter(g)) for g in groups].count("gamma") >= 2
    assert [next(iter(g)) for g in groups if "gamma" not in g] == [
        "preamble",
        "alpha",
        "beta",
        "delta",
    ]


def test_chunk_token_counts_within_bounds() -> None:
    # Arrange: paragraph-sized blocks, one giant paragraph, and a list, all far above the max.
    document = _markdown(
        Section(
            "Paragraphs",
            1,
            tuple(_paragraph(_sentences("para", 7, start=7 * i)) for i in range(12)),
        ),
        Section("Giant", 1, (_paragraph(_sentences("giant", 150)),)),
        Section(
            "Listing",
            1,
            (
                Block(
                    BlockKind.LIST,
                    "\n".join(f"- {_sentences('item', 2, start=i)}" for i in range(60)),
                ),
            ),
        ),
    )

    # Act
    chunks = _chunker().chunk(document)

    # Assert
    assert len(chunks) > 3
    for chunk in chunks:
        assert chunk.token_count == COUNTER.count(chunk.text)
        assert SETTINGS.min_tokens <= chunk.token_count <= SETTINGS.max_tokens


def test_overlap_applied() -> None:
    document = _text(_sentences("overlap", 120))

    chunks = _chunker().chunk(document)

    assert len(chunks) >= 2
    for previous, following in itertools.pairwise(chunks):
        shared = _shared_boundary(previous.text, following.text)
        assert shared.strip()
        assert COUNTER.count(shared.strip()) <= SETTINGS.overlap_tokens
        assert shared.strip().startswith("The overlap note")  # whole sentences, not fragments


def test_overlap_starts_at_a_clause_when_the_last_sentence_is_too_long() -> None:
    clause = "the {marker} clause {i} adds a few more words of detail"
    sentence = ", ".join(clause.format(marker="long", i=i) for i in range(12)) + "."
    document = _text(" ".join(sentence.replace("clause 0", f"clause s{n}") for n in range(12)))

    chunks = _chunker().chunk(document)

    assert len(chunks) >= 2
    for previous, following in itertools.pairwise(chunks):
        shared = _shared_boundary(previous.text, following.text).strip()
        assert shared.startswith("the long clause")
        assert 0 < COUNTER.count(shared) <= SETTINGS.overlap_tokens


def test_zero_overlap_repeats_no_text() -> None:
    settings = ChunkingSettings(overlap_tokens=0)
    document = _text(_sentences("plain", 120))

    chunks = _chunker(settings).chunk(document)

    assert len(chunks) >= 2
    all_words = [word for chunk in chunks for word in _words(chunk.text)]
    assert all_words == _words(document.root.blocks[0].text)


def test_too_many_chunks_raises() -> None:
    document = _text(_sentences("limit", 200))
    chunk_count = len(_chunker().chunk(document))

    with pytest.raises(TooManyChunks) as raised:
        _chunker(max_chunks=chunk_count - 1).chunk(document)

    assert raised.value.code == "too_many_chunks"
    assert raised.value.data == {"max_chunks": chunk_count - 1}


def test_document_at_the_chunk_limit_is_chunked() -> None:
    document = _text(_sentences("limit", 200))
    chunk_count = len(_chunker().chunk(document))

    assert len(_chunker(max_chunks=chunk_count).chunk(document)) == chunk_count


_INDONESIAN_SENTENCES = (
    "Biji kopi dipetik ketika buahnya sudah merah dan matang sempurna.",
    "Petani memilah buah yang rusak, lalu mencucinya dengan air bersih.",
    "Pada proses kering, buah dijemur di atas para-para selama dua sampai empat minggu.",
    "Kupu-kupu dan serangga lain sering hinggap di sekitar tempat penjemuran.",
    "Kadar air biji harus turun hingga sekitar dua belas persen sebelum disimpan.",
    "Setelah dikeringkan, kulit tanduk dikupas dengan mesin pengupas.",
    "Biji-biji yang cacat dipisahkan secara manual oleh para pekerja.",
    "Penyangraian mengubah warna biji dari hijau menjadi cokelat tua.",
)


def test_indonesian_text_chunks_cleanly() -> None:
    # Arrange: long Indonesian paragraphs with affixed and reduplicated words.
    sentences = [
        f"{sentence[:-1]} pada tahap ke-{i}."
        for i in range(40)
        for sentence in _INDONESIAN_SENTENCES[i % 4 : i % 4 + 4]
    ]
    paragraphs = [" ".join(sentences[i : i + 12]) for i in range(0, len(sentences), 12)]
    document = _markdown(
        Section("Pengolahan pascapanen", 1, tuple(_paragraph(p) for p in paragraphs)),
    )

    # Act
    chunks = _chunker().chunk(document)

    # Assert: within bounds, every sentence intact in some chunk, every chunk ends a sentence.
    assert len(chunks) >= 2
    assert all(chunk.token_count <= SETTINGS.max_tokens for chunk in chunks)
    assert all(sentence in "\n".join(c.text for c in chunks) for sentence in sentences)
    for chunk in chunks:
        body = chunk.text.removeprefix("# Pengolahan pascapanen\n\n")
        assert body != chunk.text
        assert body.endswith(".")
        assert body[0].isupper()
        assert "kupu-\n" not in body
        assert set(re.split(r"(?<=\.)\s+", body)) <= set(sentences)  # no sentence is cut


def test_each_chunk_keeps_heading_trail_and_document_path() -> None:
    document = _markdown(
        Section(
            "Monitoring",
            1,
            children=(
                Section(
                    "Gas emissions",
                    2,
                    tuple(_paragraph(_sentences("gas", 8, start=8 * i)) for i in range(8)),
                ),
            ),
        ),
    )

    chunks = _chunker().chunk(document, document_path=("unit-1", "part-b"))

    assert len(chunks) >= 2
    for chunk in chunks:
        assert chunk.heading_trail == ("Monitoring", "Gas emissions")
        assert chunk.document_path == ("unit-1", "part-b")
        assert chunk.text.startswith("# Monitoring\n## Gas emissions\n\n")


def test_small_subsections_merge_within_their_top_level_section() -> None:
    document = _markdown(
        Section(
            "Monitoring",
            1,
            (_paragraph(_sentences("intro", 2)),),
            children=(
                Section("Seismic", 2, (_paragraph(_sentences("seismic", 3)),)),
                Section("Gas", 2, (_paragraph(_sentences("gas", 3)),)),
            ),
        ),
    )

    (chunk,) = _chunker().chunk(document)

    assert chunk.heading_trail == ("Monitoring",)
    assert chunk.text.startswith("# Monitoring\n\nThe intro note")
    assert "\n\n## Seismic\n\nThe seismic note" in chunk.text
    assert "\n\n## Gas\n\nThe gas note" in chunk.text


def test_ordinals_are_sequential_from_zero() -> None:
    document = _markdown(
        Section("One", 1, (_paragraph(_sentences("one", 90)),)),
        Section("Two", 1, (_paragraph(_sentences("two", 5)),)),
    )

    chunks = _chunker().chunk(document)

    assert [chunk.ordinal for chunk in chunks] == list(range(len(chunks)))


def test_pdf_chunks_record_their_page_range() -> None:
    blocks = tuple(_paragraph(_sentences(f"page{page}", 20), page=page) for page in range(1, 7))
    document = ParsedDocument(MediaType.PDF, Section(None, 0, blocks=blocks), page_count=6)

    chunks = _chunker().chunk(document)

    assert len(chunks) >= 2
    assert chunks[0].page_start == 1
    assert chunks[-1].page_end == 6
    assert all(c.page_start is not None and c.page_end is not None for c in chunks)
    assert all(c.page_start <= c.page_end for c in chunks if c.page_start and c.page_end)


def test_text_chunks_have_no_pages_or_heading_trail() -> None:
    (chunk,) = _chunker().chunk(_text(_sentences("short", 4)))

    assert (chunk.page_start, chunk.page_end) == (None, None)
    assert chunk.heading_trail == ()
    assert chunk.text == _sentences("short", 4)


def test_word_longer_than_a_chunk_is_split_without_losing_characters() -> None:
    settings = ChunkingSettings(min_tokens=10, max_tokens=64, overlap_tokens=0)
    word = "x" * 1000
    document = _text(word)

    chunks = _chunker(settings).chunk(document)

    assert len(chunks) > 1
    assert "".join(chunk.text for chunk in chunks) == word
    assert all(chunk.token_count <= settings.max_tokens for chunk in chunks)


def test_overlong_heading_trail_is_trimmed_from_the_outside() -> None:
    settings = ChunkingSettings(min_tokens=20, max_tokens=120, overlap_tokens=10)
    outer = " ".join(["outer"] * 40)
    document = _markdown(
        Section(
            outer,
            1,
            children=(Section("Inner", 2, (_paragraph(_sentences("inner", 20)),)),),
        ),
    )

    chunks = _chunker(settings).chunk(document)

    assert len(chunks) >= 2
    for chunk in chunks:
        assert chunk.heading_trail == (outer, "Inner")
        assert chunk.text.startswith("## Inner\n\n")
        assert chunk.token_count <= settings.max_tokens


def test_document_without_blocks_has_no_chunks() -> None:
    document = _markdown(Section("Empty", 1))

    assert _chunker().chunk(document) == ()


def test_chunking_is_deterministic() -> None:
    document = _markdown(
        Section("One", 1, (_paragraph(_sentences("one", 90)),)),
        blocks=(_paragraph(_sentences("pre", 3)),),
    )

    first: tuple[Chunk, ...] = _chunker().chunk(document)

    assert _chunker().chunk(document) == first


def test_chunks_keep_every_source_word() -> None:
    paragraphs = [_sentences("cover", 9, start=9 * i) for i in range(15)]
    document = _markdown(Section("Cover", 1, tuple(_paragraph(p) for p in paragraphs)))

    chunks = _chunker().chunk(document)

    chunk_words = {word for chunk in chunks for word in _words(chunk.text)}
    assert set(_words(" ".join(paragraphs))) <= chunk_words


def test_short_split_tail_rejoins_its_section_without_repeating_overlap() -> None:
    # Own blocks too big for one split chunk (overlap reserved) but fitting one chunk without
    # it; a child section keeps the whole subtree from fitting.
    head, tail = _sentences("head", 34), _sentences("tail", 11)
    document = _markdown(
        Section(
            "Parent",
            1,
            (_paragraph(head), _paragraph(tail)),
            children=(Section("Child", 2, (_paragraph(_sentences("child", 25)),)),),
        ),
    )

    chunks = _chunker().chunk(document)

    assert [chunk.text for chunk in chunks] == [
        f"# Parent\n\n{head}\n\n{tail}",
        f"# Parent\n## Child\n\n{_sentences('child', 25)}",
    ]


def test_small_child_sections_merge_into_the_previous_chunk() -> None:
    document = _markdown(
        Section(
            "Parent",
            1,
            (_paragraph(_sentences("intro", 55)),),
            children=(
                Section("Small one", 2, (_paragraph(_sentences("one", 3)),)),
                Section("Small two", 2, (_paragraph(_sentences("two", 3)),)),
            ),
        ),
    )

    chunks = _chunker().chunk(document)

    assert len(chunks) == 2
    assert chunks[-1].heading_trail == ("Parent",)
    assert "\n\n## Small one\n\nThe one note" in chunks[-1].text
    assert "\n\n## Small two\n\nThe two note" in chunks[-1].text
    assert all(SETTINGS.min_tokens <= c.token_count <= SETTINGS.max_tokens for c in chunks)


def test_chunker_rejects_a_chunk_limit_below_one() -> None:
    with pytest.raises(ValueError, match="max_chunks"):
        _chunker(max_chunks=0)
