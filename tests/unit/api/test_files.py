"""File upload route boundary behavior with a fake use-case layer (P1-29)."""

import pytest

from qumind.core.documents.errors import DocumentNotFound, FileTooLarge
from qumind.core.ingestion.errors import UnsupportedMediaType
from tests.unit.api.conftest import VALID_KEY, ClientFactory

HEADERS = {"Authorization": f"Bearer {VALID_KEY}"}
URL = "/v1/namespaces/ns/collections/col/documents/doc/files"


def _calls(make_client: ClientFactory) -> list[tuple[str, tuple[object, ...]]]:
    return list(make_client.app.state.documents.calls)  # type: ignore[attr-defined]


async def test_upload_passes_bytes_and_media_type_and_maps_response(
    make_client: ClientFactory,
) -> None:
    client = make_client()

    response = await client.post(
        URL, files={"file": ("a.pdf", b"%PDF-1.7", "application/pdf")}, headers=HEADERS
    )

    assert response.status_code == 200
    assert response.json() == {"document": "doc", "status": "pending", "outcome": "content_changed"}
    assert _calls(make_client) == [
        ("attach_file", ("ns", "col", "doc", b"%PDF-1.7", "application/pdf"))
    ]


async def test_upload_without_file_field_returns_422(make_client: ClientFactory) -> None:
    client = make_client()

    response = await client.post(
        URL, files={"other": ("a.txt", b"x", "text/plain")}, headers=HEADERS
    )

    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"
    assert _calls(make_client) == []


async def test_malformed_multipart_returns_400(make_client: ClientFactory) -> None:
    client = make_client()

    response = await client.post(
        URL,
        content=b"--nope\r\nthis is not a valid part",
        headers={**HEADERS, "Content-Type": "multipart/form-data; boundary=BOUNDARY"},
    )

    assert response.status_code == 400
    assert response.json()["code"] == "malformed_request"
    assert _calls(make_client) == []


async def test_multipart_without_boundary_returns_400(make_client: ClientFactory) -> None:
    client = make_client()

    response = await client.post(
        URL, content=b"junk", headers={**HEADERS, "Content-Type": "multipart/form-data"}
    )

    assert response.status_code == 400
    assert response.json()["code"] == "malformed_request"


async def test_upload_requires_valid_api_key(make_client: ClientFactory) -> None:
    client = make_client()

    response = await client.post(URL, files={"file": ("a.txt", b"x", "text/plain")})

    assert response.status_code == 401


async def test_unsupported_media_type_maps_to_415_with_supported_list(
    make_client: ClientFactory,
) -> None:
    client = make_client()
    make_client.app.state.documents.attach_error = UnsupportedMediaType(  # type: ignore[attr-defined]
        supported=["text/plain"]
    )

    response = await client.post(URL, files={"file": ("a.png", b"x", "image/png")}, headers=HEADERS)

    assert response.status_code == 415
    body = response.json()
    assert body["code"] == "unsupported_media_type"
    assert body["data"] == {"supported": ["text/plain"]}


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (FileTooLarge(), 413, "file_too_large"),
        (DocumentNotFound(), 404, "document_not_found"),
    ],
)
async def test_domain_errors_map_to_http(
    make_client: ClientFactory, error: Exception, status: int, code: str
) -> None:
    client = make_client()
    make_client.app.state.documents.attach_error = error  # type: ignore[attr-defined]

    response = await client.post(
        URL, files={"file": ("a.txt", b"x", "text/plain")}, headers=HEADERS
    )

    assert response.status_code == status
    assert response.json()["code"] == code


async def test_body_over_request_limit_returns_413_before_the_route(
    make_client: ClientFactory,
) -> None:
    client = make_client(max_body=256)

    response = await client.post(
        URL, files={"file": ("a.txt", b"x" * 1000, "text/plain")}, headers=HEADERS
    )

    assert response.status_code == 413
    assert response.json()["code"] == "payload_too_large"
    assert _calls(make_client) == []
