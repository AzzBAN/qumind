"""Chunking metrics (spec §6.5 step 2) for any chunker, measured against the parsed tree.

The metrics never trust what a chunker reports about itself. Each chunk's text is aligned back
to the document's body words (headings excluded) with word shingles. That shows which
top-level group and which section a chunk's text came from, and how much source text survives.
So a chunker may prepend a heading trail or overlap neighbours: unmatched words are ignored,
and only text actually copied from two places counts as crossing a boundary.

Groups: the root's own blocks are group 0 and each top-level heading is a group. Sections: every
heading node (and the root) is one section; a chunk respects sections when its text comes from
one heading node only. A shingle that occurs more than once in a document counts toward
coverage everywhere it occurs, but never toward attribution, so repeated phrases can't fake a
crossing. Pooling: every metric is computed over all chunks of all given documents.
"""

import itertools
import time
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Protocol

from evals.metrics import jaccard, normalized_words, percentile, rate, round_metric, shingles
from evals.schema import Direction, MetricSpec
from evals.tokens import TokenCounter
from qumind.core.ingestion.parsers import ParsedDocument, Section

DEFAULT_SHINGLE_SIZE = 4
NEAR_DUPLICATE_JACCARD = 0.8
_MS_PER_SECOND = 1000
_ROOT_GROUP = 0


class Chunker(Protocol):
    """Anything that turns a parsed document into chunk texts (what gets embedded)."""

    def __call__(self, document: ParsedDocument, /) -> Sequence[str]: ...


@dataclass(frozen=True, slots=True)
class TokenBounds:
    min_tokens: int
    max_tokens: int


SPEC_TOKEN_BOUNDS = TokenBounds(min_tokens=300, max_tokens=800)  # spec §6.5 step 2


@dataclass(frozen=True, slots=True)
class SourceIndex:
    """A document's body words with their group and section, plus a shingle lookup."""

    words: tuple[str, ...]
    groups: tuple[int, ...]
    sections: tuple[int, ...]
    positions: Mapping[tuple[str, ...], tuple[int, ...]]
    shingle_size: int
    body_text: str


@dataclass(frozen=True, slots=True)
class ChunkAlignment:
    covered: frozenset[int]
    groups: frozenset[int]
    sections: frozenset[int]


def _walk(section: Section, group: int, ids: Iterator[int]) -> Iterator[tuple[int, int, str]]:
    section_id = next(ids)
    for block in section.blocks:
        yield group, section_id, block.text
    for child in section.children:
        yield from _walk(child, group, ids)


def _body_blocks(root: Section) -> Iterator[tuple[int, int, str]]:
    """``(group, section, block text)`` in document order."""
    ids = itertools.count()
    root_id = next(ids)
    for block in root.blocks:
        yield _ROOT_GROUP, root_id, block.text
    for group, child in enumerate(root.children, start=_ROOT_GROUP + 1):
        yield from _walk(child, group, ids)


def index_source(document: ParsedDocument, shingle_size: int = DEFAULT_SHINGLE_SIZE) -> SourceIndex:
    words: list[str] = []
    groups: list[int] = []
    sections: list[int] = []
    texts: list[str] = []
    for group, section, text in _body_blocks(document.root):
        block_words = normalized_words(text)
        words.extend(block_words)
        groups.extend([group] * len(block_words))
        sections.extend([section] * len(block_words))
        texts.append(text)
    positions: dict[tuple[str, ...], list[int]] = {}
    for start in range(len(words) - shingle_size + 1):
        positions.setdefault(tuple(words[start : start + shingle_size]), []).append(start)
    return SourceIndex(
        words=tuple(words),
        groups=tuple(groups),
        sections=tuple(sections),
        positions=MappingProxyType({key: tuple(value) for key, value in positions.items()}),
        shingle_size=shingle_size,
        body_text="\n\n".join(texts),
    )


def _occurrences(index: SourceIndex, probe: tuple[str, ...]) -> tuple[int, ...]:
    if len(probe) == index.shingle_size:
        return index.positions.get(probe, ())
    size = len(probe)  # a chunk (or source) shorter than one shingle: scan directly
    return tuple(
        start
        for start in range(len(index.words) - size + 1)
        if index.words[start : start + size] == probe
    )


def align_chunk(index: SourceIndex, text: str) -> ChunkAlignment:
    words = normalized_words(text)
    size = min(index.shingle_size, len(words), len(index.words))
    covered: set[int] = set()
    attributed: set[int] = set()
    for start in range(len(words) - size + 1 if size else 0):
        hits = _occurrences(index, words[start : start + size])
        for hit in hits:
            covered.update(range(hit, hit + size))
        if len(hits) == 1:
            attributed.update(range(hits[0], hits[0] + size))
    return ChunkAlignment(
        covered=frozenset(covered),
        groups=frozenset(index.groups[position] for position in attributed),
        sections=frozenset(index.sections[position] for position in attributed),
    )


@dataclass(frozen=True, slots=True)
class ChunkingMetrics:
    """Field names are the metric names without the ``chunking.`` prefix."""

    document_count: float
    chunk_count: float
    tokens_mean: float
    tokens_p10: float
    tokens_p50: float
    tokens_p90: float
    tokens_max: float
    over_max_rate: float
    under_min_rate: float
    undersized_split_rate: float
    top_level_boundary_respect: float
    section_boundary_respect: float
    source_coverage: float
    unattributed_rate: float
    duplicate_rate: float
    token_overhead: float
    latency_ms_per_document: float

    def values(self) -> tuple[tuple[str, float], ...]:
        return tuple(
            (f"chunking.{field.name}", round_metric(getattr(self, field.name)))
            for field in fields(self)
        )


@dataclass(frozen=True, slots=True)
class _Chunk:
    document: int
    tokens: int
    alignment: ChunkAlignment
    shingles: frozenset[tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class _Source:
    words: int
    covered_words: int
    tokens: int


def _run_chunker(
    documents: Sequence[ParsedDocument],
    chunker: Chunker,
    count_tokens: TokenCounter,
    shingle_size: int,
) -> tuple[list[_Chunk], list[_Source], float]:
    chunks: list[_Chunk] = []
    sources: list[_Source] = []
    elapsed = 0.0
    for document_index, document in enumerate(documents):
        index = index_source(document, shingle_size)
        started = time.perf_counter()
        texts = chunker(document)
        elapsed += time.perf_counter() - started
        covered: set[int] = set()
        for text in texts:
            alignment = align_chunk(index, text)
            covered |= alignment.covered
            text_shingles = shingles(normalized_words(text), shingle_size)
            chunks.append(_Chunk(document_index, count_tokens(text), alignment, text_shingles))
        sources.append(_Source(len(index.words), len(covered), count_tokens(index.body_text)))
    return chunks, sources, elapsed


def _duplicate_count(chunks: Sequence[_Chunk], threshold: float) -> int:
    seen: list[frozenset[tuple[str, ...]]] = []
    duplicates = 0
    for chunk in chunks:
        if any(jaccard(chunk.shingles, earlier) >= threshold for earlier in seen):
            duplicates += 1
        seen.append(chunk.shingles)
    return duplicates


def _undersized_split_count(chunks: Sequence[_Chunk], bounds: TokenBounds) -> int:
    """Chunks under the minimum that come from a section split into several chunks.

    A section that is small on its own can't reach the minimum without crossing a heading,
    so only the avoidable case (a short tail of a split) is counted.
    """
    keys = [
        (chunk.document, next(iter(chunk.alignment.sections)))
        if len(chunk.alignment.sections) == 1
        else None
        for chunk in chunks
    ]
    per_section = Counter(key for key in keys if key is not None)
    return sum(
        1
        for chunk, key in zip(chunks, keys, strict=True)
        if key is not None and chunk.tokens < bounds.min_tokens and per_section[key] > 1
    )


def _summarize(
    chunks: Sequence[_Chunk],
    sources: Sequence[_Source],
    elapsed: float,
    bounds: TokenBounds,
    near_duplicate_jaccard: float,
) -> ChunkingMetrics:
    count = len(chunks)
    tokens = [float(chunk.tokens) for chunk in chunks]
    attributed = [chunk.alignment for chunk in chunks if chunk.alignment.groups]

    def stat(q: float) -> float:
        return percentile(tokens, q) if tokens else 0.0

    return ChunkingMetrics(
        document_count=float(len(sources)),
        chunk_count=float(count),
        tokens_mean=sum(tokens) / count if count else 0.0,
        tokens_p10=stat(10),
        tokens_p50=stat(50),
        tokens_p90=stat(90),
        tokens_max=stat(100),
        over_max_rate=rate(sum(t > bounds.max_tokens for t in tokens), count, empty=0.0),
        under_min_rate=rate(sum(t < bounds.min_tokens for t in tokens), count, empty=0.0),
        undersized_split_rate=rate(_undersized_split_count(chunks, bounds), count, empty=0.0),
        top_level_boundary_respect=rate(
            sum(len(a.groups) == 1 for a in attributed), len(attributed), empty=0.0
        ),
        section_boundary_respect=rate(
            sum(len(a.sections) == 1 for a in attributed), len(attributed), empty=0.0
        ),
        source_coverage=rate(
            sum(s.covered_words for s in sources), sum(s.words for s in sources), empty=0.0
        ),
        unattributed_rate=rate(count - len(attributed), count, empty=0.0),
        duplicate_rate=rate(_duplicate_count(chunks, near_duplicate_jaccard), count, empty=0.0),
        token_overhead=rate(int(sum(tokens)), sum(s.tokens for s in sources), empty=0.0),
        latency_ms_per_document=rate(1, len(sources), empty=0.0) * elapsed * _MS_PER_SECOND,
    )


def measure_chunking(
    documents: Sequence[ParsedDocument],
    chunker: Chunker,
    *,
    count_tokens: TokenCounter,
    bounds: TokenBounds,
    shingle_size: int = DEFAULT_SHINGLE_SIZE,
    near_duplicate_jaccard: float = NEAR_DUPLICATE_JACCARD,
) -> ChunkingMetrics:
    chunks, sources, elapsed = _run_chunker(documents, chunker, count_tokens, shingle_size)
    return _summarize(chunks, sources, elapsed, bounds, near_duplicate_jaccard)


def _spec(name: str, direction: Direction, unit: str, description: str, tol: float) -> MetricSpec:
    return MetricSpec(
        name=f"chunking.{name}",
        description=description,
        unit=unit,
        direction=direction,
        tolerance=tol,
    )


_HIGHER = Direction.HIGHER_IS_BETTER
_LOWER = Direction.LOWER_IS_BETTER
_INFO = Direction.INFORMATIONAL

CHUNKING_METRICS: tuple[MetricSpec, ...] = (
    _spec("document_count", _INFO, "documents", "Documents chunked.", 0.0),
    _spec("chunk_count", _INFO, "chunks", "Chunks produced.", 0.0),
    _spec("tokens_mean", _INFO, "tokens", "Mean chunk size.", 0.0),
    _spec("tokens_p10", _INFO, "tokens", "10th percentile chunk size (nearest rank).", 0.0),
    _spec("tokens_p50", _INFO, "tokens", "Median chunk size (nearest rank).", 0.0),
    _spec("tokens_p90", _INFO, "tokens", "90th percentile chunk size (nearest rank).", 0.0),
    _spec("tokens_max", _INFO, "tokens", "Largest chunk.", 0.0),
    _spec("over_max_rate", _LOWER, "ratio", "Chunks above the maximum token bound.", 0.0),
    _spec(
        "under_min_rate",
        _INFO,
        "ratio",
        "Chunks below the minimum token bound, including sections that are small on their own.",
        0.0,
    ),
    _spec(
        "undersized_split_rate",
        _LOWER,
        "ratio",
        "Chunks below the minimum that are the remainder of a section split into several.",
        0.02,
    ),
    _spec(
        "top_level_boundary_respect",
        _HIGHER,
        "ratio",
        "Attributed chunks whose text comes from one top-level heading group.",
        0.0,
    ),
    _spec(
        "section_boundary_respect",
        _HIGHER,
        "ratio",
        "Attributed chunks whose text comes from one heading section.",
        0.0,
    ),
    _spec("source_coverage", _HIGHER, "ratio", "Body words present in some chunk.", 0.0),
    _spec("unattributed_rate", _LOWER, "ratio", "Chunks with no text traceable to source.", 0.0),
    _spec(
        "duplicate_rate",
        _LOWER,
        "ratio",
        f"Chunks whose word-shingle Jaccard with an earlier chunk is >= {NEAR_DUPLICATE_JACCARD}.",
        0.0,
    ),
    _spec(
        "token_overhead",
        _LOWER,
        "ratio",
        "Total chunk tokens / source body tokens (overlap and heading trails raise it).",
        0.05,
    ),
    _spec("latency_ms_per_document", _INFO, "ms", "Chunker wall time per document.", 0.0),
)
