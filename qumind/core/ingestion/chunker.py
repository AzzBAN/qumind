"""Structure-aware chunking (spec §6.5 step 2, plan P1-24): headings first, then paragraphs.

Every top-level heading (and the text before the first one) is a **group**, and a chunk never
takes text from two groups. Within a group the heading tree is walked top-down:

1. A section whose whole subtree fits ``max_tokens`` becomes one chunk; its subheadings are
   kept inline as markdown headings.
2. Otherwise its own blocks are packed into chunks and each child section is chunked the same
   way. Packing splits only where needed: a block that fits stays whole; a larger one is cut
   at sentences (lines for lists, tables, code, and quotes), then at clauses, then at
   whitespace, then, for a single run longer than a chunk, between characters. A dynamic
   program picks the fewest chunks, then avoids chunks under ``min_tokens``, then prefers
   paragraph boundaries, then balances sizes, so a split section has no small tail.
3. Adjacent chunks in the group merge when one is under ``min_tokens`` and the result fits.

Each chunk starts with its heading trail (outermost headings dropped if the trail would take
more than a quarter of a chunk). A chunk that continues a split section repeats up to
``overlap_tokens`` of the previous chunk's end (whole sentences, else clauses, else words).
Text is never dropped or truncated: a document that needs more than ``max_chunks`` raises
``TooManyChunks``.

Sizes use the injected ``TokenCounter`` on the exact chunk text, and ``token_count`` never
exceeds ``max_tokens``. Chunking is CPU-bound and synchronous; async callers should run it in a
worker thread.
"""

import itertools
import re
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Final

from qumind.core.config import ChunkingSettings
from qumind.core.ingestion.errors import TooManyChunks
from qumind.core.ingestion.parsers import Block, BlockKind, ParsedDocument, Section
from qumind.core.ingestion.tokens import DEFAULT_TOKEN_COUNTER, TokenCounter

# Joining two texts with at most two whitespace characters adds at most one counted token
# (see ``tokens.py``), so a chunk's count is bounded by the sum of its parts plus this per join.
JOIN_ALLOWANCE: Final = 1
# The heading trail at the top of a chunk may use at most 1/N of ``max_tokens``.
HEADER_MAX_SHARE_DIVISOR: Final = 4
_BLOCK_JOINER: Final = "\n\n"

# After ., !, ?, or an ellipsis, optionally followed by one closing quote or bracket.
_SENTENCE_BREAK = re.compile(r"(?<=[.!?\u2026])\s+|(?<=[.!?\u2026][\"'\u201d\u2019)\]])\s+")
_LINE_BREAK = re.compile(r"\n+")
_CLAUSE_BREAK = re.compile(r"(?<=[,;:])\s+")
_WHITESPACE = re.compile(r"\s+")
_PROSE_LEVELS = (_SENTENCE_BREAK, _LINE_BREAK, _CLAUSE_BREAK, _WHITESPACE)
_LINE_LEVELS = (_LINE_BREAK, _SENTENCE_BREAK, _CLAUSE_BREAK, _WHITESPACE)
_PROSE_KINDS = frozenset({BlockKind.PARAGRAPH})
_TAIL_LEVELS = (_SENTENCE_BREAK, _LINE_BREAK, _CLAUSE_BREAK, _WHITESPACE)

type _Cost = tuple[int, int, int, int]  # chunks, undersized chunks, mid-block cuts, sum of sq
_UNREACHED: Final[_Cost] = (sys.maxsize, 0, 0, 0)


@dataclass(frozen=True, slots=True)
class Chunk:
    """One chunk of a document, in document order.

    ``text`` is what gets embedded and shown to models: the heading trail as markdown headings,
    then the body. ``heading_trail`` lists the headings shared by all of the chunk's text,
    outermost first; ``document_path`` is the caller's document path keys. Pages are the
    1-based PDF page range of the chunk's own text, or ``None`` for formats without pages.
    """

    ordinal: int
    text: str
    token_count: int
    heading_trail: tuple[str, ...]
    document_path: tuple[str, ...]
    page_start: int | None
    page_end: int | None


@dataclass(frozen=True, slots=True)
class _Heading:
    level: int
    text: str

    def render(self) -> str:
        return f"{'#' * max(self.level, 1)} {self.text}"


@dataclass(frozen=True, slots=True)
class _Unit:
    """A piece of one block that fits a chunk. ``joiner`` goes before it after other text."""

    text: str
    joiner: str
    tokens: int  # counted tokens plus ``JOIN_ALLOWANCE``
    starts_block: bool
    page: int | None


@dataclass(frozen=True, slots=True)
class _Node:
    """A section with its trail and units. ``fixed_tokens`` is reserved in every split chunk."""

    id: int
    trail: tuple[_Heading, ...]
    units: tuple[_Unit, ...]
    children: tuple["_Node", ...]
    fixed_tokens: int
    body_limit: int


@dataclass(frozen=True, slots=True)
class _Segment:
    section: int
    trail: tuple[_Heading, ...]
    units: tuple[_Unit, ...]
    overlap: str = ""


@dataclass(frozen=True, slots=True)
class _Piece:
    segments: tuple[_Segment, ...]
    text: str
    tokens: int


def _render_headings(headings: Sequence[_Heading]) -> str:
    return "\n".join(heading.render() for heading in headings)


def _common_prefix(left: Sequence[_Heading], right: Sequence[_Heading]) -> int:
    length = 0
    for a, b in zip(left, right, strict=False):
        if a != b:
            break
        length += 1
    return length


def _body(segment: _Segment) -> str:
    text = segment.overlap
    for unit in segment.units:
        text = f"{text}{unit.joiner}{unit.text}" if text else unit.text
    return text


def _concat(left: tuple[_Segment, ...], right: tuple[_Segment, ...]) -> tuple[_Segment, ...]:
    """Adjacent pieces of one section become one segment again (its overlap is not needed)."""
    last, first = left[-1], right[0]
    if last.section != first.section:
        return left + right
    joined = replace(last, units=last.units + first.units)
    return (*left[:-1], joined, *right[1:])


def _split(text: str, pattern: re.Pattern[str]) -> list[tuple[str, str]]:
    """``(part, joiner before it)``; a separator with a newline becomes ``\\n``, else a space."""
    parts: list[tuple[str, str]] = []
    start, joiner = 0, ""
    for match in pattern.finditer(text):
        if match.start() > start:
            parts.append((text[start : match.start()], joiner))
        joiner = "\n" if "\n" in match.group() else " "
        start = match.end()
    if start < len(text):
        parts.append((text[start:], joiner))
    return parts


class StructureAwareChunker:
    def __init__(
        self,
        settings: ChunkingSettings,
        *,
        max_chunks: int,
        counter: TokenCounter = DEFAULT_TOKEN_COUNTER,
    ) -> None:
        if max_chunks < 1:
            raise ValueError("max_chunks must be at least 1")
        self._min = settings.min_tokens
        self._max = settings.max_tokens
        self._overlap = settings.overlap_tokens
        self._header_budget = settings.max_tokens // HEADER_MAX_SHARE_DIVISOR
        self._max_chunks = max_chunks
        self._counter = counter

    def chunk(
        self, document: ParsedDocument, *, document_path: Sequence[str] = ()
    ) -> tuple[Chunk, ...]:
        """Chunk in document order; raises ``TooManyChunks`` instead of dropping text."""
        root = self._node(document.root, (), itertools.count())
        path = tuple(document_path)
        chunks: list[Chunk] = []
        for group in (replace(root, children=()), *root.children):
            pieces = self._pieces(group)
            if len(chunks) + len(pieces) > self._max_chunks:
                raise TooManyChunks(max_chunks=self._max_chunks)
            chunks.extend(
                [
                    self._to_chunk(ordinal, piece, path)
                    for ordinal, piece in enumerate(pieces, len(chunks))
                ]
            )
        return tuple(chunks)

    # Tree and units

    def _node(self, section: Section, trail: tuple[_Heading, ...], ids: Iterator[int]) -> _Node:
        node_id = next(ids)
        if section.heading:
            trail = (*trail, _Heading(section.level, section.heading))
        header = self._header(trail)
        fixed = self._count(_render_headings(header)) + JOIN_ALLOWANCE if header else 0
        fixed += self._overlap + JOIN_ALLOWANCE if self._overlap else 0
        body_limit = self._max - fixed
        units = tuple(unit for block in section.blocks for unit in self._units(block, body_limit))
        children = tuple(self._node(child, trail, ids) for child in section.children)
        return _Node(node_id, trail, units, children, fixed, body_limit)

    def _units(self, block: Block, limit: int) -> list[_Unit]:
        levels = _PROSE_LEVELS if block.kind in _PROSE_KINDS else _LINE_LEVELS
        fragments = self._fragments(block.text, limit, levels)
        return [
            _Unit(
                text=text,
                joiner=_BLOCK_JOINER if index == 0 else joiner,
                tokens=self._count(text) + JOIN_ALLOWANCE,
                starts_block=index == 0,
                page=block.page,
            )
            for index, (text, joiner) in enumerate(fragments)
        ]

    def _fragments(
        self, text: str, limit: int, levels: Sequence[re.Pattern[str]]
    ) -> list[tuple[str, str]]:
        """Split at the coarsest level that applies, recursing only into parts still too big."""
        if self._count(text) + JOIN_ALLOWANCE <= limit:
            return [(text, "")]
        if not levels:
            return self._char_fragments(text, limit)
        parts = _split(text, levels[0])
        if len(parts) <= 1:
            return self._fragments(text, limit, levels[1:])
        fragments: list[tuple[str, str]] = []
        for part, joiner in parts:
            (first, _), *rest = self._fragments(part, limit, levels[1:])
            fragments.append((first, joiner))
            fragments.extend(rest)
        return fragments

    def _char_fragments(self, text: str, limit: int) -> list[tuple[str, str]]:
        """Longest prefixes that fit (the count only grows with length), joined with nothing."""
        fragments: list[tuple[str, str]] = []
        while text:
            low, high = 1, len(text)
            while low < high:
                middle = (low + high + 1) // 2
                if self._count(text[:middle]) + JOIN_ALLOWANCE <= limit:
                    low = middle
                else:
                    high = middle - 1
            fragments.append((text[:low], ""))
            text = text[low:]
        return fragments

    # Pieces

    def _pieces(self, node: _Node) -> list[_Piece]:
        segments = tuple(self._subtree_segments(node))
        if not segments:
            return []
        whole = self._render(segments)
        if whole.tokens <= self._max:
            return [whole]
        pieces = self._pack(node)
        for child in node.children:
            pieces.extend(self._pieces(child))
        return self._merge_small(pieces)

    def _subtree_segments(self, node: _Node) -> Iterator[_Segment]:
        if node.units:
            yield _Segment(node.id, node.trail, node.units)
        for child in node.children:
            yield from self._subtree_segments(child)

    def _pack(self, node: _Node) -> list[_Piece]:
        pieces: list[_Piece] = []
        previous: tuple[_Unit, ...] = ()
        for start, end in self._partition(node):
            units = node.units[start:end]
            overlap = self._tail(previous) if previous else ""
            pieces.append(self._render((_Segment(node.id, node.trail, units, overlap),)))
            previous = units
        return pieces

    def _partition(self, node: _Node) -> list[tuple[int, int]]:
        """Contiguous unit ranges whose tokens fit ``body_limit``, best by ``_Cost`` order."""
        units = node.units
        prefix = list(itertools.accumulate((unit.tokens for unit in units), initial=0))
        best: list[_Cost] = [(0, 0, 0, 0)] + [_UNREACHED] * len(units)
        back = [0] * (len(units) + 1)
        for end in range(1, len(units) + 1):
            start = end - 1
            while start >= 0 and prefix[end] - prefix[start] <= node.body_limit:
                count, small, cuts, squares = best[start]
                size = prefix[end] - prefix[start] + node.fixed_tokens
                cut = start > 0 and not units[start].starts_block
                cost = (count + 1, small + (size < self._min), cuts + cut, squares + size * size)
                if cost < best[end]:
                    best[end], back[end] = cost, start
                start -= 1
        ranges: list[tuple[int, int]] = []
        end = len(units)
        while end > 0:
            ranges.append((back[end], end))
            end = back[end]
        return ranges[::-1]

    def _tail(self, units: tuple[_Unit, ...]) -> str:
        """The longest end of ``units`` within ``overlap_tokens``, cut at the coarsest level."""
        if not self._overlap:
            return ""
        text = _body(_Segment(-1, (), units))
        for pattern in _TAIL_LEVELS:
            tail = ""
            for match in reversed(list(pattern.finditer(text))):
                candidate = text[match.end() :]
                if self._count(candidate) > self._overlap:
                    break
                tail = candidate
            if tail:
                return tail
        return ""

    def _merge_small(self, pieces: list[_Piece]) -> list[_Piece]:
        merged: list[_Piece] = []
        for piece in pieces:
            if merged and min(merged[-1].tokens, piece.tokens) < self._min:
                candidate = self._render(_concat(merged[-1].segments, piece.segments))
                if candidate.tokens <= self._max:
                    merged[-1] = candidate
                    continue
            merged.append(piece)
        return merged

    # Rendering

    def _header(self, trail: tuple[_Heading, ...]) -> tuple[_Heading, ...]:
        """The innermost part of ``trail`` that fits the header budget."""
        for start in range(len(trail)):
            kept = trail[start:]
            if self._count(_render_headings(kept)) + JOIN_ALLOWANCE <= self._header_budget:
                return kept
        return ()

    def _render(self, segments: tuple[_Segment, ...]) -> _Piece:
        parts: list[str] = []
        previous: tuple[_Heading, ...] | None = None
        for segment in segments:
            if previous is None:
                headings = self._header(segment.trail)
            else:
                headings = segment.trail[_common_prefix(previous, segment.trail) :]
            if headings:
                parts.append(_render_headings(headings))
            parts.append(_body(segment))
            previous = segment.trail
        text = _BLOCK_JOINER.join(parts)
        return _Piece(segments, text, self._count(text))

    def _to_chunk(self, ordinal: int, piece: _Piece, path: tuple[str, ...]) -> Chunk:
        trails = [segment.trail for segment in piece.segments]
        shared = min((_common_prefix(trails[0], trail) for trail in trails), default=0)
        pages = [u.page for s in piece.segments for u in s.units if u.page is not None]
        return Chunk(
            ordinal=ordinal,
            text=piece.text,
            token_count=piece.tokens,
            heading_trail=tuple(heading.text for heading in trails[0][:shared]),
            document_path=path,
            page_start=min(pages, default=None),
            page_end=max(pages, default=None),
        )

    def _count(self, text: str) -> int:
        return self._counter.count(text)
