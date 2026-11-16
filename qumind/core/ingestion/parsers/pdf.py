"""PDF text extraction with pypdfium2 (B2, O3), run in a worker thread.

pypdfium2 returns text with line breaks but no heading structure, so a PDF parses to a
single root section of paragraph blocks, each tagged with its 1-based page. Paragraph
breaks are recovered from layout: a vertical gap clearly larger than the page's usual line
pitch, a change in font height, or text moving back up the page (a new column). Pages with
no text layer contribute nothing; a PDF with no text at all raises ``NoExtractableText``.

Text comes from ``get_text_range`` because its indices line up with PDFium's char boxes;
pypdfium2 documents it as UCS-2 only, so characters outside the Basic Multilingual Plane
(e.g. emoji) may be lost. Latin-script text, including Indonesian, is unaffected. Images
are ignored in v1.
"""

import asyncio
import threading
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import pairwise

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_raw

from qumind.core.ingestion.errors import DocumentUnreadable, NoExtractableText, UnreadableReason
from qumind.core.ingestion.parsers.base import (
    Block,
    BlockKind,
    MediaType,
    ParsedDocument,
    Section,
    clean_text,
)

# PDFium is not thread-safe, not even across separate documents, so every call into it from
# any thread in this process is serialized. Process-wide by necessity, not by preference.
_PDFIUM_LOCK = threading.Lock()

_LINE_BREAK = "\r\n"
# A gap this many times the usual line pitch starts a new paragraph.
PARAGRAPH_GAP_RATIO = 1.5
# Consecutive lines whose font heights differ by more than this ratio (e.g. a heading above
# body text) belong to different paragraphs.
FONT_HEIGHT_CHANGE_RATIO = 1.2
# Pitches are bucketed to this many points to find the usual one.
PITCH_BUCKET_POINTS = 0.5
# PDFium folds a hyphen at a line end and the line break into one U+FFFE ("maybe
# hyphenation"). It becomes "-" again: dropping it would corrupt Indonesian reduplication
# (titik-titik) and compounds, while keeping it costs at most a readable "evapo-ration".
_PDFIUM_HYPHENATION_MARK = "\ufffe"


@dataclass(frozen=True, slots=True)
class _Line:
    text: str
    bottom: float | None = None  # loose box of the first visible char, PDF points
    height: float | None = None


def _unreadable_reason(error: Exception) -> UnreadableReason:
    is_password = getattr(error, "err_code", None) == pdfium_raw.FPDF_ERR_PASSWORD
    return "encrypted" if is_password else "corrupt"


def _page_lines(textpage: pdfium.PdfTextPage) -> list[_Line]:
    text = str(textpage.get_text_range())
    # Geometry is only trustworthy when each text index maps onto the same char index.
    has_geometry = len(text) == int(textpage.count_chars())
    lines: list[_Line] = []
    offset = 0
    for raw in text.split(_LINE_BREAK):
        first_visible = next((i for i, char in enumerate(raw) if not char.isspace()), None)
        if first_visible is None or not has_geometry:
            lines.append(_Line(raw))
        else:
            _left, bottom, _right, top = textpage.get_charbox(offset + first_visible, loose=True)
            lines.append(_Line(raw, bottom=float(bottom), height=float(top) - float(bottom)))
        offset += len(raw) + len(_LINE_BREAK)
    return lines


def _usual_pitch(lines: Sequence[_Line]) -> float | None:
    """The most common downward distance between consecutive lines (ties: the smallest)."""
    positions = [line.bottom for line in lines if line.bottom is not None]
    pitches = [
        round((upper - lower) / PITCH_BUCKET_POINTS) * PITCH_BUCKET_POINTS
        for upper, lower in pairwise(positions)
        if upper > lower
    ]
    if not pitches:
        return None
    counts = Counter(pitches)
    return min(counts, key=lambda pitch: (-counts[pitch], pitch))


def _starts_paragraph(previous: _Line, line: _Line, pitch: float | None) -> bool:
    if pitch is None or previous.bottom is None or line.bottom is None:
        return False
    if previous.height and line.height:
        taller, shorter = max(previous.height, line.height), min(previous.height, line.height)
        if taller > shorter * FONT_HEIGHT_CHANGE_RATIO:
            return True
    gap = previous.bottom - line.bottom
    return gap <= 0 or gap > pitch * PARAGRAPH_GAP_RATIO


def _join_lines(lines: Sequence[str]) -> str:
    """Wrapped lines become one line; a line ending in a hyphen joins without a space."""
    joined = ""
    for line in (line.strip() for line in lines):
        if not joined:
            joined = line
        elif joined.endswith("-"):
            joined += line
        else:
            joined += " " + line
    return joined.replace(_PDFIUM_HYPHENATION_MARK, "-")


def _paragraphs(lines: Sequence[_Line]) -> Iterator[str]:
    pitch = _usual_pitch(lines)
    current: list[str] = []
    previous: _Line | None = None
    for line in lines:
        if not line.text.strip():
            if current:
                yield _join_lines(current)
            current, previous = [], None
            continue
        if current and previous is not None and _starts_paragraph(previous, line, pitch):
            yield _join_lines(current)
            current = []
        current.append(line.text)
        previous = line
    if current:
        yield _join_lines(current)


def _page_blocks(document: pdfium.PdfDocument, index: int) -> list[Block]:
    page = document[index]
    try:
        textpage = page.get_textpage()
        try:
            lines = _page_lines(textpage)
        finally:
            textpage.close()
    finally:
        page.close()
    texts = (clean_text(paragraph).strip() for paragraph in _paragraphs(lines))
    return [Block(BlockKind.PARAGRAPH, text, page=index + 1) for text in texts if text]


def _extract_blocks(content: bytes) -> tuple[int, list[Block]]:
    with _PDFIUM_LOCK:
        try:
            document = pdfium.PdfDocument(content)
        except pdfium.PdfiumError as error:
            raise DocumentUnreadable(
                MediaType.PDF.value, reason=_unreadable_reason(error)
            ) from error
        try:
            page_count = len(document)
            blocks = [
                block for index in range(page_count) for block in _page_blocks(document, index)
            ]
        except pdfium.PdfiumError as error:
            raise DocumentUnreadable(MediaType.PDF.value, reason="corrupt") from error
        finally:
            document.close()
    return page_count, blocks


def parse_pdf(content: bytes) -> ParsedDocument:
    page_count, blocks = _extract_blocks(content)
    if not blocks:
        raise NoExtractableText(MediaType.PDF.value, page_count=page_count)
    root = Section(heading=None, level=0, blocks=tuple(blocks))
    return ParsedDocument(MediaType.PDF, root, page_count=page_count)


class PdfParser:
    async def parse(self, content: bytes) -> ParsedDocument:
        return await asyncio.to_thread(parse_pdf, content)
