"""Fetch route boundary behavior with a fake use-case layer (P1-30f)."""

import pytest
from structlog.testing import capture_logs

from qumind.core.documents.errors import DocumentNotFound, InvalidFetchUrl
from tests.unit.api.conftest import VALID_KEY, ClientFactory

HEADERS = {"Authorization": f"Bearer {VALID_KEY}"}
URL = "/v1/namespaces/ns/collections/col/documents/doc/files/fetch"
FILE_URL = "https://files.example.com/a.md?X-Signature=sekret-token"
MAX_URL_LENGTH = 2048


def _calls(make_client: ClientFactory) -> list[tuple[str, tuple[object, ...]]]:
    return list(make_client.app.state.documents.calls)  # type: ignore[attr-defined]  # app is set on the factory by make_client


async def test_fetch_route_passes_url_through_and_maps_response(
    make_client: ClientFactory,
) -> None:
    client = make_client()

    response = await client.post(URL, json={"url": FILE_URL}, headers=HEADERS)

    assert response.status_code == 200
    assert response.json() == {"document": "doc", "status": "pending", "outcome": "fetch_queued"}
    assert _calls(make_client) == [("request_fetch", ("ns", "col", "doc", FILE_URL))]
    assert "sekret-token" not in response.text


async def test_fetch_route_extra_field_returns_422(make_client: ClientFactory) -> None:
    client = make_client()

    response = await client.post(URL, json={"url": FILE_URL, "content_type": "x"}, headers=HEADERS)

    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"
    assert _calls(make_client) == []


async def test_fetch_route_missing_url_returns_422(make_client: ClientFactory) -> None:
    client = make_client()

    response = await client.post(URL, json={}, headers=HEADERS)

    assert response.status_code == 422
    assert _calls(make_client) == []


async def test_fetch_route_invalid_url_error_maps_to_422_without_the_url(
    make_client: ClientFactory,
) -> None:
    client = make_client()
    make_client.app.state.documents.fetch_error = InvalidFetchUrl()  # type: ignore[attr-defined]  # app is set on the factory by make_client

    response = await client.post(URL, json={"url": FILE_URL}, headers=HEADERS)

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_fetch_url"
    assert "sekret-token" not in response.text


async def test_fetch_route_unknown_document_maps_to_404(make_client: ClientFactory) -> None:
    client = make_client()
    make_client.app.state.documents.fetch_error = DocumentNotFound()  # type: ignore[attr-defined]  # app is set on the factory by make_client

    response = await client.post(URL, json={"url": FILE_URL}, headers=HEADERS)

    assert response.status_code == 404
    assert response.json()["code"] == "document_not_found"


async def test_fetch_route_requires_valid_api_key(make_client: ClientFactory) -> None:
    client = make_client()

    response = await client.post(URL, json={"url": FILE_URL})

    assert response.status_code == 401


async def test_fetch_route_malformed_json_returns_400(make_client: ClientFactory) -> None:
    client = make_client()

    response = await client.post(
        URL, content=b"{nope", headers={**HEADERS, "Content-Type": "application/json"}
    )

    assert response.status_code == 400
    assert response.json()["code"] == "malformed_request"


async def test_fetch_route_over_length_signed_url_422_never_echoes_url_or_logs_body(
    make_client: ClientFactory,
) -> None:
    client = make_client(max_body=MAX_URL_LENGTH * 4)
    token = "tok" + "z" * MAX_URL_LENGTH
    signed = f"https://files.example.com/a.md?X-Signature={token}"

    with capture_logs() as logs:
        response = await client.post(URL, json={"url": signed}, headers=HEADERS)

    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"
    assert token not in response.text
    assert "files.example.com" not in response.text
    assert token not in repr(logs)
    assert _calls(make_client) == []


async def test_fetch_route_success_never_logs_the_url(make_client: ClientFactory) -> None:
    client = make_client()

    with capture_logs() as logs:
        response = await client.post(URL, json={"url": FILE_URL}, headers=HEADERS)

    assert response.status_code == 200
    assert "sekret-token" not in repr(logs)


@pytest.mark.parametrize("method", ["GET", "PUT", "DELETE", "PATCH"])
async def test_fetch_route_is_post_only(make_client: ClientFactory, method: str) -> None:
    client = make_client()

    response = await client.request(method, URL, headers=HEADERS)

    assert response.status_code == 405
