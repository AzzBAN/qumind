"""Media-type resolution: the allow-list of parseable types and its error."""

import pytest

from qumind.core.errors import QumindError
from qumind.core.ingestion.errors import UnsupportedMediaType
from qumind.core.ingestion.parsers import MediaType, parse_document, parser_for, resolve_media_type


@pytest.mark.parametrize(
    "media_type",
    ["image/png", "text/html", "application/msword", "", "markdown", "application/pdf+zip"],
)
async def test_unsupported_mime_rejected(media_type: str) -> None:
    with pytest.raises(UnsupportedMediaType) as caught:
        await parse_document(b"Some text.", media_type)

    assert caught.value.code == "unsupported_media_type"
    assert caught.value.data == {"supported": ["application/pdf", "text/markdown", "text/plain"]}
    assert caught.value.message == UnsupportedMediaType.default_message


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("text/markdown", MediaType.MARKDOWN),
        ("Text/Markdown; charset=utf-8", MediaType.MARKDOWN),
        ("text/x-markdown", MediaType.MARKDOWN),
        (" text/plain ", MediaType.TEXT),
        ("text/plain;charset=UTF-8", MediaType.TEXT),
        ("APPLICATION/PDF", MediaType.PDF),
    ],
)
def test_media_type_resolution_ignores_case_whitespace_and_parameters(
    raw: str, expected: MediaType
) -> None:
    assert resolve_media_type(raw) is expected


@pytest.mark.parametrize("media_type", list(MediaType))
def test_every_supported_media_type_has_a_parser(media_type: MediaType) -> None:
    parser = parser_for(media_type)

    assert callable(parser.parse)


def test_unsupported_media_type_is_a_domain_error() -> None:
    assert issubclass(UnsupportedMediaType, QumindError)
