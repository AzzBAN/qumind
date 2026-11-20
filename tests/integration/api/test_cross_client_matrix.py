"""Every route that names a ``{namespace}`` answers 404 to another client app (plan P1-50).

The routes come from the app's own OpenAPI document, so a route added later is picked up
automatically and fails ``test_every_namespace_route_has_a_cross_client_case`` until it is given
a case below. Each case runs as client app A against a namespace that belongs to client app B
(with a collection, a document, and a job in it), then compares row counts and the queue to show
the request read nothing and changed nothing.
"""

import uuid
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from pydantic import SecretStr
from sqlalchemy import text

from qumind.api.app import create_app
from qumind.core.db.engine import create_engine
from qumind.core.jobs.queue import InMemoryTaskQueue
from qumind.core.jobs.registry import PipelineRegistry
from tests.fakes.echo_pipeline import ECHO_PIPELINE
from tests.integration.api.conftest import SeedApp, SeededApp
from tests.support.postgres import DbUrls
from tests.unit.api.conftest import make_settings

pytestmark = pytest.mark.integration

NS = "private"
COLLECTION = "col"
DOCUMENT = "doc"
JOB_ID = str(uuid.uuid4())
NS_BASE = "/v1/namespaces/{namespace}"
COLL = f"{NS_BASE}/collections/{{collection}}"
DOC = f"{COLL}/documents/{{document}}"
FETCH_URL = "https://files.example.com/a.md"
ECHO_BODY = {
    "pipeline": "echo",
    "idempotency_key": "cross-client",
    "input": {"collection_ids": [str(uuid.uuid4())], "embedding_model": "m"},
}

type RouteKey = tuple[str, str]  # (HTTP method, OpenAPI path template)


@dataclass(frozen=True, slots=True)
class Case:
    """How to call one route; ``is_own_upsert`` marks the one route that creates, not rejects."""

    kwargs: dict[str, Any] = field(default_factory=dict)
    is_own_upsert: bool = False


CASES: dict[RouteKey, Case] = {
    ("put", NS_BASE): Case(is_own_upsert=True),
    ("delete", NS_BASE): Case(),
    ("post", f"{NS_BASE}/freeze"): Case(),
    ("post", f"{NS_BASE}/unfreeze"): Case(),
    ("put", COLL): Case({"json": {}}),
    ("delete", COLL): Case(),
    ("get", f"{COLL}/status"): Case(),
    ("get", f"{COLL}/topics"): Case(),
    ("put", DOC): Case({"json": {"content": "hijacked"}}),
    ("delete", DOC): Case(),
    ("post", f"{DOC}/files"): Case({"files": {"file": ("f.txt", b"hijacked", "text/plain")}}),
    ("post", f"{DOC}/files/fetch"): Case({"json": {"url": FETCH_URL}}),
    ("post", f"{NS_BASE}/jobs"): Case({"json": ECHO_BODY}),
    ("post", f"{NS_BASE}/retrievals"): Case({"json": {"collection_keys": [COLLECTION]}}),
    ("post", f"{NS_BASE}/similarity/pairs"): Case(
        {"json": {"texts": ["alpha", "beta"], "min_score": 0.5}}
    ),
    ("get", f"{NS_BASE}/jobs/{{job_id}}"): Case(),
}


def namespace_routes() -> list[RouteKey]:
    """Every (method, path) in the app's OpenAPI whose path contains ``{namespace}``."""
    registry = PipelineRegistry()
    registry.register(ECHO_PIPELINE)
    app = create_app(
        make_settings(),
        auth=MagicMock(),
        readiness=[],
        namespaces=MagicMock(),
        documents=MagicMock(),
        reads=MagicMock(),
        jobs=MagicMock(),
        retrievals=MagicMock(),
        similarity=MagicMock(),
        pipelines=registry,
    )
    paths: dict[str, dict[str, Any]] = app.openapi()["paths"]
    return sorted(
        (method, path)
        for path, operations in paths.items()
        if "{namespace}" in path
        for method in operations
    )


ROUTES = namespace_routes()


def _url(template: str) -> str:
    return template.format(namespace=NS, collection=COLLECTION, document=DOCUMENT, job_id=JOB_ID)


async def _row_counts(urls: DbUrls) -> dict[str, int]:
    """Row count of every public table, read as superuser (it bypasses row-level security)."""
    engine = create_engine(SecretStr(urls.superuser), pool_size=1)
    try:
        async with engine.connect() as conn:
            names = (
                (
                    await conn.execute(
                        text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
                    )
                )
                .scalars()
                .all()
            )
            return {
                name: (await conn.execute(text(f'SELECT count(*) FROM "{name}"'))).scalar_one()  # noqa: S608
                for name in sorted(names)
            }
    finally:
        await engine.dispose()


async def _populate(api: httpx.AsyncClient, owner: SeededApp) -> None:
    """Client app B's namespace with a collection, a document, and a queued job."""
    h = owner.headers
    assert (await api.put(_url(NS_BASE), headers=h)).status_code == 200
    assert (await api.put(_url(COLL), json={}, headers=h)).status_code == 200
    assert (
        await api.put(_url(DOC), json={"content": "private text"}, headers=h)
    ).status_code == 200
    assert (await api.post(_url(f"{NS_BASE}/jobs"), json=ECHO_BODY, headers=h)).status_code == 202


def test_matrix_enumerates_the_namespace_routes_of_the_app() -> None:
    assert len(ROUTES) >= len(CASES) > 0
    assert all("{namespace}" in path for _, path in ROUTES)


def test_every_namespace_route_has_a_cross_client_case() -> None:
    uncovered = [route for route in ROUTES if route not in CASES]
    stale = [route for route in CASES if route not in ROUTES]

    assert uncovered == [], f"add a cross-client case for: {uncovered}"
    assert stale == [], f"cases for routes that no longer exist: {stale}"


@pytest.mark.parametrize(("method", "template"), ROUTES, ids=[f"{m} {p}" for m, p in ROUTES])
async def test_other_client_apps_namespace_is_404_with_no_data_and_no_side_effects(
    method: str,
    template: str,
    api: httpx.AsyncClient,
    seed_app: SeedApp,
    queue: InMemoryTaskQueue,
    migrated_db: DbUrls,
) -> None:
    case = CASES.get((method, template))
    assert case is not None, f"{method} {template} has no cross-client case"
    owner = await seed_app("owner")
    caller = await seed_app("caller")
    await _populate(api, owner)
    rows_before = await _row_counts(migrated_db)
    queued_before = len(queue.pending)

    response = await api.request(method, _url(template), headers=caller.headers, **case.kwargs)

    rows_after = await _row_counts(migrated_db)
    changed = {t for t in rows_after if rows_after[t] != rows_before[t]}
    if case.is_own_upsert:
        # Namespace keys are per client app: the caller creates its own namespace of that key.
        assert response.status_code == 200
        assert changed == {"namespace"}
        assert rows_after["namespace"] == rows_before["namespace"] + 1
    else:
        assert response.status_code == 404, response.text
        assert response.json()["code"] == "namespace_not_found"
        assert set(response.json()) <= {"code", "message", "system_message", "data", "server_time"}
        for private in (NS, COLLECTION, DOCUMENT, "private text", JOB_ID):
            assert private not in response.json()["message"]
        assert changed == set()
        assert len(queue.pending) == queued_before
    owner_view = await api.get(_url(f"{COLL}/status"), headers=owner.headers)
    assert owner_view.status_code == 200
    assert owner_view.json()["document_count"] == 1
