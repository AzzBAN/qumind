"""Namespace route wiring: auth, path parameters, response shape (no database)."""

import pytest

from tests.unit.api.conftest import VALID_KEY, ClientFactory, FakeNamespaces

AUTH = {"Authorization": f"Bearer {VALID_KEY}"}


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("PUT", "/v1/namespaces/ns"),
        ("POST", "/v1/namespaces/ns/freeze"),
        ("POST", "/v1/namespaces/ns/unfreeze"),
        ("DELETE", "/v1/namespaces/ns"),
    ],
)
async def test_namespace_routes_require_bearer_key(
    make_client: ClientFactory, method: str, path: str
) -> None:
    client = make_client()

    response = await client.request(method, path)

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert response.json()["code"] == "invalid_api_key"


async def test_put_passes_client_app_and_key_and_hides_internal_ids(
    make_client: ClientFactory,
) -> None:
    client = make_client()
    fake: FakeNamespaces = make_client.app.state.namespaces  # type: ignore[attr-defined]

    response = await client.put("/v1/namespaces/org-1", headers=AUTH)

    assert response.status_code == 200
    assert set(response.json()) == {"namespace", "status", "frozen_at", "created_at"}
    assert [(c[0], c[2]) for c in fake.calls] == [("put", "org-1")]


async def test_freeze_of_unknown_namespace_maps_to_404_envelope(
    make_client: ClientFactory,
) -> None:
    client = make_client()

    response = await client.post("/v1/namespaces/nope/freeze", headers=AUTH)

    assert response.status_code == 404
    assert response.json()["code"] == "namespace_not_found"


@pytest.mark.parametrize("key", ["a b", "a@b", "caf%C3%A9", "%EF%BC%A1bc", ".hidden", "-lead"])
async def test_put_rejects_disallowed_namespace_keys_with_422(
    make_client: ClientFactory, key: str
) -> None:
    client = make_client()
    fake: FakeNamespaces = make_client.app.state.namespaces  # type: ignore[attr-defined]

    response = await client.put(f"/v1/namespaces/{key}", headers=AUTH)

    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"
    assert fake.calls == []


@pytest.mark.parametrize("key", ["a%2Fb", "a/b"])
async def test_put_namespace_key_containing_slash_never_reaches_the_service_and_is_404(
    make_client: ClientFactory, key: str
) -> None:
    client = make_client()
    fake: FakeNamespaces = make_client.app.state.namespaces  # type: ignore[attr-defined]

    response = await client.put(f"/v1/namespaces/{key}", headers=AUTH)

    assert response.status_code == 404
    assert fake.calls == []


async def test_put_accepts_key_with_all_allowed_punctuation(make_client: ClientFactory) -> None:
    client = make_client()

    response = await client.put("/v1/namespaces/A0._:~-z", headers=AUTH)

    assert response.status_code == 200
    assert response.json()["namespace"] == "A0._:~-z"


async def test_put_accepts_255_char_key_and_rejects_256(make_client: ClientFactory) -> None:
    client = make_client()

    ok = await client.put(f"/v1/namespaces/{'a' * 255}", headers=AUTH)
    too_long = await client.put(f"/v1/namespaces/{'a' * 256}", headers=AUTH)

    assert ok.status_code == 200
    assert too_long.status_code == 422
    assert too_long.json()["code"] == "validation_error"


async def test_keys_are_case_sensitive(make_client: ClientFactory) -> None:
    client = make_client()

    lower = await client.put("/v1/namespaces/org", headers=AUTH)
    upper = await client.put("/v1/namespaces/ORG", headers=AUTH)

    assert (lower.json()["namespace"], upper.json()["namespace"]) == ("org", "ORG")


async def test_delete_returns_202_with_empty_body_and_passes_the_key(
    make_client: ClientFactory,
) -> None:
    client = make_client()
    fake: FakeNamespaces = make_client.app.state.namespaces  # type: ignore[attr-defined]
    await client.put("/v1/namespaces/org-1", headers=AUTH)

    response = await client.delete("/v1/namespaces/org-1", headers=AUTH)

    assert (response.status_code, response.content) == (202, b"")
    assert [(c[0], c[2]) for c in fake.calls] == [("put", "org-1"), ("purge", "org-1")]


async def test_delete_of_unknown_or_already_purging_namespace_maps_to_404_envelope(
    make_client: ClientFactory,
) -> None:
    client = make_client()
    await client.put("/v1/namespaces/org-1", headers=AUTH)
    await client.delete("/v1/namespaces/org-1", headers=AUTH)

    repeated = await client.delete("/v1/namespaces/org-1", headers=AUTH)
    unknown = await client.delete("/v1/namespaces/nope", headers=AUTH)

    assert repeated.status_code == unknown.status_code == 404
    assert repeated.json()["code"] == unknown.json()["code"] == "namespace_not_found"
