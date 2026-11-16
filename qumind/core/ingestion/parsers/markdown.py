"""Markdown (CommonMark plus tables, via markdown-it-py) to a heading tree of source blocks.

Only top-level headings shape the tree; a heading inside a list or quote stays in that
block's text. Block text is the verbatim source lines, so lists, tables, and code keep
their markdown syntax. Raw HTML is never interpreted: it stays as literal text.
"""

import asyncio
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from markdown_it import MarkdownIt
from markdown_it.token import Token

from qumind.core.ingestion.errors import NoExtractableText
from qumind.core.ingestion.parsers.base import (
    Block,
    BlockKind,
    MediaType,
    ParsedDocument,
    Section,
    clean_text,
    decode_utf8,
)

_TOP_LEVEL = 0
_BLOCK_KINDS: Mapping[str, BlockKind] = MappingProxyType(
    {
        "paragraph_open": BlockKind.PARAGRAPH,
        "bullet_list_open": BlockKind.LIST,
        "ordered_list_open": BlockKind.LIST,
        "table_open": BlockKind.TABLE,
        "fence": BlockKind.CODE,
        "code_block": BlockKind.CODE,
        "blockquote_open": BlockKind.QUOTE,
    }
)
_INLINE_TEXT_TYPES = frozenset({"text", "code_inline"})
_INLINE_BREAK_TYPES = frozenset({"softbreak", "hardbreak"})


@dataclass(slots=True)
class _SectionBuilder:
    heading: str | None
    level: int
    blocks: list[Block] = field(default_factory=list)
    children: list["_SectionBuilder"] = field(default_factory=list)

    def build(self) -> Section:
        return Section(
            heading=self.heading,
            level=self.level,
            blocks=tuple(self.blocks),
            children=tuple(child.build() for child in self.children),
        )


def _markdown() -> MarkdownIt:
    return MarkdownIt("commonmark", {"html": False}).enable("table")


def _inline_text(tokens: Iterable[Token]) -> Iterable[str]:
    for token in tokens:
        if token.type in _INLINE_TEXT_TYPES:
            yield token.content
        elif token.type in _INLINE_BREAK_TYPES:
            yield " "
        elif token.children:
            yield from _inline_text(token.children)


def _heading_text(inline: Token) -> str:
    """Plain heading text: inline markup dropped, whitespace collapsed."""
    return " ".join("".join(_inline_text(inline.children or ())).split())


def _source_text(lines: Sequence[str], line_map: Sequence[int]) -> str:
    start, end = line_map
    return "\n".join(lines[start:end]).strip("\n")


def _build_tree(text: str) -> Section:
    lines = text.split("\n")
    tokens = _markdown().parse(text)
    root = _SectionBuilder(heading=None, level=0)
    stack = [root]
    for index, token in enumerate(tokens):
        if token.level != _TOP_LEVEL or token.nesting < 0:
            continue
        if token.type == "heading_open":
            heading = _heading_text(tokens[index + 1])
            if not heading:
                continue
            level = int(token.tag.removeprefix("h"))
            while stack[-1].level >= level:
                stack.pop()
            section = _SectionBuilder(heading=heading, level=level)
            stack[-1].children.append(section)
            stack.append(section)
            continue
        kind = _BLOCK_KINDS.get(token.type)
        if kind is None or token.map is None:
            continue  # thematic breaks carry no text
        block_text = _source_text(lines, token.map)
        if block_text.strip():
            stack[-1].blocks.append(Block(kind, block_text))
    return root.build()


def parse_markdown(content: bytes) -> ParsedDocument:
    text = clean_text(decode_utf8(content, MediaType.MARKDOWN))
    root = _build_tree(text)
    if not root.blocks and not root.children:
        raise NoExtractableText(MediaType.MARKDOWN.value)
    return ParsedDocument(MediaType.MARKDOWN, root)


class MarkdownParser:
    """Parsing is CPU-bound and documents can be large, so it runs in a worker thread."""

    async def parse(self, content: bytes) -> ParsedDocument:
        return await asyncio.to_thread(parse_markdown, content)
