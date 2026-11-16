"""Plain text: one root section whose paragraphs are separated by blank lines."""

import re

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

_BLANK_LINES = re.compile(r"\n{2,}")


def parse_text(content: bytes) -> ParsedDocument:
    text = clean_text(decode_utf8(content, MediaType.TEXT))
    paragraphs = (part.strip() for part in _BLANK_LINES.split(text))
    blocks = tuple(Block(BlockKind.PARAGRAPH, part) for part in paragraphs if part)
    if not blocks:
        raise NoExtractableText(MediaType.TEXT.value)
    return ParsedDocument(MediaType.TEXT, Section(heading=None, level=0, blocks=blocks))


class TextParser:
    """Linear and cheap, so it runs inline rather than in a worker thread."""

    async def parse(self, content: bytes) -> ParsedDocument:
        return parse_text(content)
