"""Document and collection route boundary behavior with a fake use-case layer."""

import pytest

from qumind.core.documents.schemas import DocumentUpsert
from tests.unit.api.conftest import VALID_KEY, ClientFactory

HEADERS = {"Authorization": f"Bearer {VALID_KEY}"}
DOC = "/v1/namespaces/ns/collections/col/documents/doc"


async def test_put_document_passes_parsed_body_and_maps_response(
    make_client: ClientFactory,
) -> None:
    client = make_client()

    response = await client.put(
        DOC, json={"content": "hi", "content_type": "text/plain"}, headers=HEADERS
    )

    assert response.status_code == 200
    assert response.json() == {"document": "doc", "status": "pending", "outcome": "created"}
    ((name, args),) = _calls(make_client)
    assert name == "put_document"
    body = args[3]
    assert isinstance(body, DocumentUpsert)
    assert body.content_type == "text/plain"


def _calls(make_client: ClientFactory) -> list[tuple[str, tuple[object, ...]]]:
    return list(make_client.app.state.documents.calls)  # type: ignore[attr-defined]


@pytest.mark.parametrize("field", ["content", "path", "metadata"])
async def test_put_document_explicit_null_is_422(make_client: ClientFactory, field: str) -> None:
    client = make_client()

    response = await client.put(DOC, json={field: None}, headers=HEADERS)

    assert response.status_code == 422
    assert _calls(make_client) == []


async def test_put_document_unknown_field_is_422(make_client: ClientFactory) -> None:
    client = make_client()

    response = await client.put(DOC, json={"bogus": 1}, headers=HEADERS)

    assert response.status_code == 422


async def test_put_document_unparseable_json_is_400(make_client: ClientFactory) -> None:
    client = make_client()

    response = await client.put(
        DOC, content=b"{not json", headers={**HEADERS, "Content-Type": "application/json"}
    )

    assert response.status_code == 400


async def test_put_collection_without_body_is_accepted(make_client: ClientFactory) -> None:
    client = make_client()

    response = await client.put("/v1/namespaces/ns/collections/col", headers=HEADERS)

    assert response.status_code == 200
    assert response.json()["collection"] == "col"


async def test_deletes_return_204_without_body(make_client: ClientFactory) -> None:
    client = make_client()

    doc = await client.delete(DOC, headers=HEADERS)
    col = await client.delete("/v1/namespaces/ns/collections/col", headers=HEADERS)

    assert (doc.status_code, col.status_code) == (204, 204)
    assert doc.content == col.content == b""


async def test_document_routes_require_api_key(make_client: ClientFactory) -> None:
    client = make_client()

    response = await client.delete(DOC)

    assert response.status_code == 401
