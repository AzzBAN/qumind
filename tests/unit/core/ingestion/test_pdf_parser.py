"""PDF parser (pypdfium2): text per page, paragraphs from layout gaps, scanned-PDF rejection."""

import asyncio

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_raw
import pytest

from qumind.core.ingestion.errors import DocumentUnreadable, NoExtractableText
from qumind.core.ingestion.parsers import BlockKind, MediaType, parse_document
from tests.fixtures.documents import build_pdfs
from tests.unit.core.ingestion.parser_files import FIXTURE_DIR, fixture_bytes

PDF = "application/pdf"


async def test_pdf_extracts_text_per_page() -> None:
    content = fixture_bytes("text_pages.pdf")

    parsed = await parse_document(content, PDF)

    assert parsed.media_type is MediaType.PDF
    assert parsed.page_count == 3
    pages = {block.page for block in parsed.root.blocks}
    assert pages == {1, 3}  # page 2 is blank and contributes nothing
    english = " ".join(block.text for block in parsed.root.blocks if block.page == 1)
    indonesian = " ".join(block.text for block in parsed.root.blocks if block.page == 3)
    assert "Heat from the sun turns surface water into vapour." in english
    assert "Panas matahari mengubah air menjadi uap." in indonesian
    assert "Panas" not in english
    assert "Heat" not in indonesian


async def test_pdf_splits_paragraphs_on_vertical_gaps_and_joins_wrapped_lines() -> None:
    content = fixture_bytes("text_pages.pdf")

    parsed = await parse_document(content, PDF)

    page_three = [block.text for block in parsed.root.blocks if block.page == 3]
    assert page_three == [
        "Siklus Air",
        "Air bergerak di antara lautan, udara, dan daratan dalam siklus yang "
        "tidak pernah berhenti. Panas matahari mengubah air menjadi uap.",
        "Uap air naik, mendingin, lalu mengembun menjadi titik-titik air yang "
        "membentuk awan. Titik air yang berat jatuh sebagai hujan.",
    ]
    assert {block.kind for block in parsed.root.blocks} == {BlockKind.PARAGRAPH}
    assert parsed.root.children == ()


async def test_pdf_line_ending_in_hyphen_joins_without_space() -> None:
    content = build_pdfs.build_text_pdf(
        [(("Uap air mengembun menjadi titik-", "titik air yang membentuk awan."),)]
    )

    parsed = await parse_document(content, PDF)

    assert [block.text for block in parsed.root.blocks] == [
        "Uap air mengembun menjadi titik-titik air yang membentuk awan."
    ]


async def test_pdf_larger_heading_font_starts_a_new_paragraph_without_a_gap() -> None:
    page = (("Siklus Air",), ("Air bergerak di antara lautan,", "udara, dan daratan."))
    content = build_pdfs.build_text_pdf([page], heading_size=20, paragraph_gap=False)

    parsed = await parse_document(content, PDF)

    assert [block.text for block in parsed.root.blocks] == [
        "Siklus Air",
        "Air bergerak di antara lautan, udara, dan daratan.",
    ]


async def test_pdf_lines_at_the_usual_pitch_and_same_font_stay_one_paragraph() -> None:
    page = (("Siklus Air",), ("Air bergerak di antara lautan,", "udara, dan daratan."))
    content = build_pdfs.build_text_pdf([page], paragraph_gap=False)

    parsed = await parse_document(content, PDF)

    assert [block.text for block in parsed.root.blocks] == [
        "Siklus Air Air bergerak di antara lautan, udara, dan daratan."
    ]


async def test_pdf_second_column_starts_a_new_paragraph() -> None:
    content = build_pdfs.build_two_column_pdf(
        ("The left column starts here", "and ends here."),
        ("Kolom kanan dimulai di sini", "dan berakhir di sini."),
    )

    parsed = await parse_document(content, PDF)

    assert [block.text for block in parsed.root.blocks] == [
        "The left column starts here and ends here.",
        "Kolom kanan dimulai di sini dan berakhir di sini.",
    ]


async def test_scanned_pdf_raises_no_extractable_text() -> None:
    content = fixture_bytes("scanned.pdf")

    with pytest.raises(NoExtractableText) as caught:
        await parse_document(content, PDF)

    assert caught.value.code == "no_extractable_text"
    assert caught.value.data == {"media_type": PDF, "page_count": 1}


@pytest.mark.parametrize(
    "content",
    [b"", b"not a pdf at all", fixture_bytes("text_pages.pdf")[:400]],
    ids=["empty", "garbage", "truncated"],
)
async def test_corrupt_pdf_raises_document_unreadable(content: bytes) -> None:
    with pytest.raises(DocumentUnreadable) as caught:
        await parse_document(content, PDF)

    assert caught.value.data == {"media_type": PDF, "reason": "corrupt"}


async def test_concurrent_pdf_parses_all_succeed() -> None:
    content = fixture_bytes("text_pages.pdf")

    results = await asyncio.gather(*(parse_document(content, PDF) for _ in range(8)))

    assert all(result == results[0] for result in results)


@pytest.mark.parametrize("name", sorted(build_pdfs.FIXTURES))
def test_pdf_fixtures_match_generator(name: str) -> None:
    expected = build_pdfs.FIXTURES[name]()

    assert (FIXTURE_DIR / name).read_bytes() == expected


async def test_password_protected_pdf_reports_encrypted(monkeypatch: pytest.MonkeyPatch) -> None:
    # Building an encrypted fixture needs RC4/MD5 by hand; fake PDFium's password error instead.
    def refuse_password(*_args: object, **_kwargs: object) -> None:
        raise pdfium.PdfiumError("Failed to load document", err_code=pdfium_raw.FPDF_ERR_PASSWORD)

    monkeypatch.setattr(pdfium, "PdfDocument", refuse_password)

    with pytest.raises(DocumentUnreadable) as caught:
        await parse_document(fixture_bytes("text_pages.pdf"), PDF)

    assert caught.value.data == {"media_type": PDF, "reason": "encrypted"}
