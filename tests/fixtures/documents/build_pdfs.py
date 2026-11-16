"""Generate the synthetic PDF fixtures in this directory (stdlib only, byte-for-byte stable).

Run ``uv run python -m tests.fixtures.documents.build_pdfs`` after changing the content below.
``test_pdf_fixtures_match_generator`` fails if the committed files drift from this script.

- ``text_pages.pdf``: three pages (English text, a blank page, Indonesian text), base-14
  Helvetica with WinAnsiEncoding, so no font file is embedded.
- ``scanned.pdf``: one page that holds only an image, like a scan with no text layer.
"""

from collections.abc import Callable, Sequence
from pathlib import Path

FIXTURE_DIR = Path(__file__).parent
PAGE_WIDTH = 595
PAGE_HEIGHT = 842
FONT_SIZE = 12
LINE_HEIGHT = 16
LEFT_MARGIN = 72
TOP_Y = 770

type Paragraph = Sequence[str]  # one paragraph, already wrapped into lines
type PageText = Sequence[Paragraph]

ENGLISH_PAGE: PageText = (
    ("The Water Cycle",),
    (
        "Water moves between the oceans, the air, and the land in a continuous",
        "cycle. Heat from the sun turns surface water into vapour.",
    ),
    (
        "As the vapour rises it cools and condenses into tiny droplets that form",
        "clouds. When the droplets grow heavy they fall as rain or snow.",
    ),
)

INDONESIAN_PAGE: PageText = (
    ("Siklus Air",),
    (
        "Air bergerak di antara lautan, udara, dan daratan dalam siklus yang",
        "tidak pernah berhenti. Panas matahari mengubah air menjadi uap.",
    ),
    (
        "Uap air naik, mendingin, lalu mengembun menjadi titik-titik air yang",
        "membentuk awan. Titik air yang berat jatuh sebagai hujan.",
    ),
)

# Two by two grey pixels: enough for pdfium to see an image object and no text.
_IMAGE_PIXELS = bytes([0x20, 0x80, 0x80, 0xE0])


def _escape(text: str) -> bytes:
    raw = text.encode("cp1252")
    return raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


def _text_stream(
    page: PageText,
    *,
    x: int = LEFT_MARGIN,
    heading_size: int | None = None,
    paragraph_gap: bool = True,
) -> bytes:
    """Lines at a fixed pitch. ``heading_size`` sets the first paragraph's font size."""
    ops = [b"BT", b"%d TL" % LINE_HEIGHT, b"%d %d Td" % (x, TOP_Y)]
    for index, paragraph in enumerate(page):
        size = heading_size if index == 0 and heading_size is not None else FONT_SIZE
        ops.append(b"/F1 %d Tf" % size)
        for line in paragraph:
            ops.append(b"(" + _escape(line) + b") Tj T*")
        if paragraph_gap:
            ops.append(b"T*")  # blank line between paragraphs
    ops.append(b"ET")
    return b"\n".join(ops)


def _stream(dictionary: bytes, data: bytes) -> bytes:
    return b"<< " + dictionary + b" /Length %d >>\nstream\n" % len(data) + data + b"\nendstream"


def _serialize(objects: Sequence[bytes]) -> bytes:
    """Objects are numbered from 1 in order; object 1 must be the catalog."""
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref_at = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\n" % (len(objects) + 1)
    out += b"startxref\n%d\n%%%%EOF\n" % xref_at
    return bytes(out)


def _first_shared_ref(page_count: int) -> int:
    """Objects: catalog (1), page tree (2), a page and its content per page, then shared."""
    return 3 + 2 * page_count


def _document(contents: Sequence[bytes], resources: bytes, shared: Sequence[bytes]) -> bytes:
    page_count = len(contents)
    kids = b" ".join(b"%d 0 R" % (3 + 2 * i) for i in range(page_count))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [" + kids + b"] /Count %d >>" % page_count,
    ]
    for i, content in enumerate(contents):
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %d %d]" % (PAGE_WIDTH, PAGE_HEIGHT)
            + b" /Resources "
            + resources
            + b" /Contents %d 0 R >>" % (3 + 2 * i + 1)
        )
        objects.append(_stream(b"", content))
    return _serialize([*objects, *shared])


def _helvetica_document(contents: Sequence[bytes]) -> bytes:
    resources = b"<< /Font << /F1 %d 0 R >> >>" % _first_shared_ref(len(contents))
    font = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
    return _document(contents, resources, [font])


def build_text_pdf(
    pages: Sequence[PageText], *, heading_size: int | None = None, paragraph_gap: bool = True
) -> bytes:
    """One PDF page per entry; an empty entry yields a blank page."""
    return _helvetica_document(
        [
            _text_stream(page, heading_size=heading_size, paragraph_gap=paragraph_gap)
            if page
            else b""
            for page in pages
        ]
    )


def build_two_column_pdf(left: Paragraph, right: Paragraph) -> bytes:
    """One page; the left column is drawn first, then the right one from the top again."""
    column_gap = PAGE_WIDTH // 2 - LEFT_MARGIN
    content = _text_stream((left,)) + b"\n" + _text_stream((right,), x=LEFT_MARGIN + column_gap)
    return _helvetica_document([content])


def build_text_pages_pdf() -> bytes:
    return build_text_pdf((ENGLISH_PAGE, (), INDONESIAN_PAGE))


def build_scanned_pdf() -> bytes:
    pages = (b"q 400 0 0 400 100 300 cm /Im1 Do Q",)
    resources = b"<< /XObject << /Im1 %d 0 R >> >>" % _first_shared_ref(len(pages))
    image = _stream(
        b"/Type /XObject /Subtype /Image /Width 2 /Height 2"
        b" /ColorSpace /DeviceGray /BitsPerComponent 8",
        _IMAGE_PIXELS,
    )
    return _document(pages, resources, [image])


FIXTURES: dict[str, Callable[[], bytes]] = {
    "text_pages.pdf": build_text_pages_pdf,
    "scanned.pdf": build_scanned_pdf,
}


def main() -> None:
    for name, build in FIXTURES.items():
        (FIXTURE_DIR / name).write_bytes(build())


if __name__ == "__main__":
    main()
