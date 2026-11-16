"""Document parsers (spec §6.5 step 1): media type → ``DocumentParser`` → ``ParsedDocument``.

``resolve_media_type`` is the allow-list check (usable at upload time); ``parse_document``
is what indexing calls. Parse failures raise ``DocumentParseError`` subclasses.
"""

from types import MappingProxyType
from typing import Final, assert_never

from qumind.core.ingestion.errors import UnsupportedMediaType
from qumind.core.ingestion.parsers.base import (
    Block,
    BlockKind,
    DocumentParser,
    MediaType,
    ParsedDocument,
    Section,
)
from qumind.core.ingestion.parsers.markdown import MarkdownParser
from qumind.core.ingestion.parsers.pdf import PdfParser
from qumind.core.ingestion.parsers.text import TextParser

__all__ = [
    "SUPPORTED_MEDIA_TYPES",
    "Block",
    "BlockKind",
    "DocumentParser",
    "MediaType",
    "ParsedDocument",
    "Section",
    "parse_document",
    "parser_for",
    "resolve_media_type",
]

SUPPORTED_MEDIA_TYPES: Final = tuple(sorted(media_type.value for media_type in MediaType))
_ALIASES = MappingProxyType({"text/x-markdown": MediaType.MARKDOWN})


def resolve_media_type(raw: str) -> MediaType:
    """Map a MIME type (case, whitespace, and parameters ignored) onto the allow-list."""
    essence = raw.split(";", 1)[0].strip().lower()
    alias = _ALIASES.get(essence)
    if alias is not None:
        return alias
    try:
        return MediaType(essence)
    except ValueError:
        raise UnsupportedMediaType(supported=SUPPORTED_MEDIA_TYPES) from None


def parser_for(media_type: str) -> DocumentParser:
    resolved = resolve_media_type(media_type)
    match resolved:
        case MediaType.MARKDOWN:
            return MarkdownParser()
        case MediaType.TEXT:
            return TextParser()
        case MediaType.PDF:
            return PdfParser()
        case _:
            assert_never(resolved)


async def parse_document(content: bytes, media_type: str) -> ParsedDocument:
    return await parser_for(media_type).parse(content)
