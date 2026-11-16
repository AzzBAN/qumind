"""Parser output model, the ``DocumentParser`` Protocol, and shared text normalization."""

import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from qumind.core.ingestion.errors import DocumentUnreadable


class MediaType(StrEnum):
    """Parseable media types (the allow-list). Values are canonical MIME essences."""

    MARKDOWN = "text/markdown"
    TEXT = "text/plain"
    PDF = "application/pdf"


class BlockKind(StrEnum):
    PARAGRAPH = "paragraph"
    LIST = "list"
    TABLE = "table"
    CODE = "code"
    QUOTE = "quote"


@dataclass(frozen=True, slots=True)
class Block:
    """One unit of body text. The chunker may split a block but never merges across sections.

    ``text`` is the block's source (markdown syntax kept, so lists and tables stay legible).
    ``page`` is the 1-based PDF page, or ``None`` for formats without pages.
    """

    kind: BlockKind
    text: str
    page: int | None = None


@dataclass(frozen=True, slots=True)
class Section:
    """A heading and everything under it. The root has ``heading=None`` and ``level=0``.

    ``blocks`` come before ``children`` in document order. A child's level is always
    deeper than its parent's, but levels may skip (an h3 directly under an h1).
    """

    heading: str | None
    level: int
    blocks: tuple[Block, ...] = ()
    children: tuple["Section", ...] = ()


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    media_type: MediaType
    root: Section
    page_count: int | None = None


class DocumentParser(Protocol):
    async def parse(self, content: bytes) -> ParsedDocument:
        """Parse raw bytes; raises ``DocumentParseError`` subclasses, never returns no text."""
        ...


_NEWLINES = re.compile(r"\r\n?|[\v\f\u2028\u2029]")
# C0/C1 controls except tab and newline, plus BOMs and noncharacters left mid-text.
_INVISIBLE = re.compile(r"[\x00-\x08\x0e-\x1f\x7f-\x9f\ufeff\ufffe\uffff]")
_TRAILING_SPACE = re.compile(r"[ \t]+$", re.MULTILINE)


def decode_utf8(content: bytes, media_type: MediaType) -> str:
    """Strict UTF-8 (a leading BOM is dropped). Anything else is unreadable, never guessed."""
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise DocumentUnreadable(media_type.value, reason="invalid_encoding") from error


def clean_text(text: str) -> str:
    """NFC, ``\\n`` line endings, no control characters, no trailing spaces on any line."""
    text = _NEWLINES.sub("\n", text)
    text = _INVISIBLE.sub("", text)
    text = _TRAILING_SPACE.sub("", text)
    return unicodedata.normalize("NFC", text)
