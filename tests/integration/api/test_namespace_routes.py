"""Namespace routes through the real DB as the non-owner runtime role."""

import uuid

import httpx
import pytest

from qumind.core.jobs.queue import InMemoryTaskQueue
from tests.integration.api.conftest import SeedApp
from tests.integration.seeding import owner_engine, seed_namespace, set_namespace_status
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration


async def test_put_namespace_is_idempotent(api: httpx.AsyncClient, seed_app: SeedApp) -> None:
    app = await seed_app("a")

    first = await api.put("/v1/namespaces/org-42", headers=app.headers)
    second = await api.put("/v1/namespaces/org-42", headers=app.headers)

    assert first.status_code == second.status_code == 200
    assert first.json() == second.json()
    assert first.json()["namespace"] == "org-42"
    assert first.json()["status"] == "active"
    assert first.json()["frozen_at"] is None


async def test_put_namespace_requires_valid_api_key(
    api: httpx.AsyncClient, seed_app: SeedApp
) -> None:
    await seed_app("a")

    response = await api.put("/v1/namespaces/org-42", headers={"Authorization": "Bearer nope"})

    assert response.status_code == 401
    assert response.json()["code"] == "invalid_api_key"


async def test_other_client_apps_namespace_returns_404(
    api: httpx.AsyncClient, seed_app: SeedApp
) -> None:
    app_a = await seed_app("a")
    app_b = await seed_app("b")
    await api.put("/v1/namespaces/private", headers=app_b.headers)

    freeze = await api.post("/v1/namespaces/private/freeze", headers=app_a.headers)
    unfreeze = await api.post("/v1/namespaces/private/unfreeze", headers=app_a.headers)

    assert freeze.status_code == unfreeze.status_code == 404
    assert freeze.json()["code"] == "namespace_not_found"
    still = await api.put("/v1/namespaces/private", headers=app_b.headers)
    assert still.json()["status"] == "active"


async def test_same_key_in_two_client_apps_is_two_namespaces(
    api: httpx.AsyncClient, seed_app: SeedApp
) -> None:
    app_a = await seed_app("a")
    app_b = await seed_app("b")
    await api.put("/v1/namespaces/shared", headers=app_a.headers)
    await api.put("/v1/namespaces/shared", headers=app_b.headers)

    await api.post("/v1/namespaces/shared/freeze", headers=app_a.headers)

    b_view = await api.put("/v1/namespaces/shared", headers=app_b.headers)
    assert b_view.json()["status"] == "active"


async def test_freeze_then_unfreeze(api: httpx.AsyncClient, seed_app: SeedApp) -> None:
    app = await seed_app("a")
    await api.put("/v1/namespaces/ns", headers=app.headers)

    frozen = await api.post("/v1/namespaces/ns/freeze", headers=app.headers)
    frozen_again = await api.post("/v1/namespaces/ns/freeze", headers=app.headers)
    put_while_frozen = await api.put("/v1/namespaces/ns", headers=app.headers)
    unfrozen = await api.post("/v1/namespaces/ns/unfreeze", headers=app.headers)
    unfrozen_again = await api.post("/v1/namespaces/ns/unfreeze", headers=app.headers)

    assert frozen.status_code == 200
    assert frozen.json()["status"] == "frozen"
    assert frozen.json()["frozen_at"] is not None
    assert frozen_again.json() == frozen.json()
    assert put_while_frozen.json()["status"] == "frozen"
    assert unfrozen.json()["status"] == "active"
    assert unfrozen.json()["frozen_at"] is None
    assert unfrozen_again.json() == unfrozen.json()


async def test_freeze_unknown_namespace_returns_404(
    api: httpx.AsyncClient, seed_app: SeedApp
) -> None:
    app = await seed_app("a")

    response = await api.post("/v1/namespaces/missing/freeze", headers=app.headers)

    assert response.status_code == 404
    assert response.json()["code"] == "namespace_not_found"


async def test_purging_namespace_is_404_and_put_is_409(
    api: httpx.AsyncClient, seed_app: SeedApp, migrated_db: DbUrls
) -> None:
    app = await seed_app("a")
    async with owner_engine(migrated_db) as eng:
        ns_id: uuid.UUID = await seed_namespace(eng, app.client_app_id, "going")
        await set_namespace_status(eng, app.client_app_id, ns_id, "purging")

    freeze = await api.post("/v1/namespaces/going/freeze", headers=app.headers)
    put = await api.put("/v1/namespaces/going", headers=app.headers)

    assert freeze.status_code == 404
    assert put.status_code == 409
    assert put.json()["code"] == "namespace_purging"


async def test_namespace_key_over_255_chars_is_422(
    api: httpx.AsyncClient, seed_app: SeedApp
) -> None:
    app = await seed_app("a")

    response = await api.put(f"/v1/namespaces/{'x' * 256}", headers=app.headers)

    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"


async def test_delete_namespace_returns_202_then_404_and_blocks_put_with_409(
    api: httpx.AsyncClient, seed_app: SeedApp, queue: InMemoryTaskQueue
) -> None:
    app = await seed_app("a")
    await api.put("/v1/namespaces/doomed", headers=app.headers)

    deleted = await api.delete("/v1/namespaces/doomed", headers=app.headers)
    repeated = await api.delete("/v1/namespaces/doomed", headers=app.headers)
    frozen = await api.post("/v1/namespaces/doomed/freeze", headers=app.headers)
    recreated = await api.put("/v1/namespaces/doomed", headers=app.headers)

    assert (deleted.status_code, deleted.content) == (202, b"")
    assert (repeated.status_code, repeated.json()["code"]) == (404, "namespace_not_found")
    assert (frozen.status_code, frozen.json()["code"]) == (404, "namespace_not_found")
    assert (recreated.status_code, recreated.json()["code"]) == (409, "namespace_purging")
    assert [task.name for task in queue.pending] == ["purge_namespace"]


async def test_put_during_purge_returns_409_namespace_purging(
    api: httpx.AsyncClient, seed_app: SeedApp, migrated_db: DbUrls
) -> None:
    app = await seed_app("a")
    async with owner_engine(migrated_db) as eng:
        ns = await seed_namespace(eng, app.client_app_id, "busy")
        await set_namespace_status(eng, app.client_app_id, ns, "purging")

    response = await api.put("/v1/namespaces/busy", headers=app.headers)

    assert response.status_code == 409
    assert response.json()["code"] == "namespace_purging"


async def test_delete_namespace_is_allowed_when_frozen(
    api: httpx.AsyncClient, seed_app: SeedApp
) -> None:
    app = await seed_app("a")
    await api.put("/v1/namespaces/cold", headers=app.headers)
    await api.post("/v1/namespaces/cold/freeze", headers=app.headers)

    response = await api.delete("/v1/namespaces/cold", headers=app.headers)

    assert response.status_code == 202


async def test_delete_of_another_client_apps_namespace_is_404_and_changes_nothing(
    api: httpx.AsyncClient, seed_app: SeedApp, queue: InMemoryTaskQueue
) -> None:
    app_a = await seed_app("a")
    app_b = await seed_app("b")
    await api.put("/v1/namespaces/private", headers=app_b.headers)

    response = await api.delete("/v1/namespaces/private", headers=app_a.headers)

    assert (response.status_code, response.json()["code"]) == (404, "namespace_not_found")
    assert (await api.put("/v1/namespaces/private", headers=app_b.headers)).status_code == 200
    assert queue.pending == ()


async def test_delete_namespace_requires_valid_api_key(api: httpx.AsyncClient) -> None:
    response = await api.delete("/v1/namespaces/x", headers={"Authorization": "Bearer nope"})

    assert response.status_code == 401
