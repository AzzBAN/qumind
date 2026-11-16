"""Plain-text parser: paragraphs split on blank lines, one root section."""

import pytest

from qumind.core.ingestion.errors import DocumentUnreadable, NoExtractableText
from qumind.core.ingestion.parsers import BlockKind, MediaType, parse_document
from tests.unit.core.ingestion.parser_files import fixture_bytes


async def test_text_splits_paragraphs_on_blank_lines() -> None:
    content = fixture_bytes("water_cycle.en.txt")

    parsed = await parse_document(content, "text/plain")

    assert parsed.media_type is MediaType.TEXT
    assert parsed.root.heading is None
    assert parsed.root.children == ()
    assert [block.text for block in parsed.root.blocks] == [
        "The Water Cycle",
        "Water moves between the oceans, the air, and the land in a continuous cycle.\n"
        "Heat from the sun turns surface water into vapour.",
        "As the vapour rises it cools and condenses into tiny droplets that form clouds.",
        "When the droplets grow heavy they fall as rain or snow.",
    ]
    assert {block.kind for block in parsed.root.blocks} == {BlockKind.PARAGRAPH}


async def test_indonesian_text_keeps_reduplicated_words_intact() -> None:
    content = fixture_bytes("siklus_air.id.txt")

    parsed = await parse_document(content, "text/plain")

    texts = [block.text for block in parsed.root.blocks]
    assert len(texts) == 4
    assert texts[0] == "Siklus Air"
    assert "titik-titik air" in texts[2]


async def test_text_normalizes_bom_crlf_and_control_characters() -> None:
    content = "\ufeffBaris satu\r\nbaris\x00 dua  \r\n\r\n\x07Paragraf dua\r\n".encode()

    parsed = await parse_document(content, "text/plain")

    assert [block.text for block in parsed.root.blocks] == [
        "Baris satu\nbaris dua",
        "Paragraf dua",
    ]


async def test_text_composes_decomposed_unicode() -> None:
    content = "Cafe\u0301 di Jakarta".encode()

    parsed = await parse_document(content, "text/plain")

    assert parsed.root.blocks[0].text == "Caf\u00e9 di Jakarta"


@pytest.mark.parametrize("content", [b"", b" \n\t\r\n  ", "\ufeff".encode()])
async def test_text_without_text_raises_no_extractable_text(content: bytes) -> None:
    with pytest.raises(NoExtractableText):
        await parse_document(content, "text/plain")


async def test_text_invalid_utf8_raises_document_unreadable() -> None:
    latin1 = "Kafe di Jakarta: caf\u00e9".encode("latin-1")

    with pytest.raises(DocumentUnreadable) as caught:
        await parse_document(latin1, "text/plain")

    assert caught.value.code == "document_unreadable"
    assert caught.value.data == {"media_type": "text/plain", "reason": "invalid_encoding"}
