"""Job routes through the real DB as the non-owner runtime role (plan P1-42)."""

import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from qumind.core.config import ModelRole, ModelRoleSettings
from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.ingestion.commands import DocumentCommands
from qumind.core.jobs.queue import InMemoryTaskQueue
from qumind.core.jobs.registry import PipelineRegistry
from qumind.core.jobs.tasks import RUN_JOB_TASK
from qumind.core.metering.schemas import JobUsage
from qumind.core.metering.service import MeteringService
from qumind.core.tenancy.service import NamespaceService
from qumind.core.usage_types import AttemptOutcome, ModelCallUsage, ModelOperation
from tests.integration.api.conftest import SeedApp, build_app
from tests.integration.retrieval.rig import MODEL, make_collection, make_document
from tests.integration.seeding import owner_engine, seed_job
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration

COLLECTION = str(uuid.uuid4())
GENERATOR = ModelRoleSettings.model_validate(
    {
        "base_url": "http://g.local/v1",
        "model": "gen",
        "input_cost_micros_per_1m_tokens": 1_000_000,
        "output_cost_micros_per_1m_tokens": 2_000_000,
    }
)


def _body(key: str = "req-1", **overrides: Any) -> dict[str, Any]:
    job_input = {"collection_ids": [COLLECTION], "embedding_model": "embed-v1"} | overrides
    return {"pipeline": "echo", "idempotency_key": key, "input": job_input}


async def _namespace_id(app_db: Database, app_id: uuid.UUID, key: str) -> uuid.UUID:
    async with app_db.unit_of_work(RlsContext(client_app_id=app_id)) as session:
        return (await NamespaceService().get_by_external_key(session, app_id, key)).id


async def test_post_job_returns_202_then_200_on_duplicate_and_queues_once(
    api: httpx.AsyncClient, seed_app: SeedApp, queue: InMemoryTaskQueue
) -> None:
    app = await seed_app("a")
    await api.put("/v1/namespaces/ns", headers=app.headers)

    first = await api.post("/v1/namespaces/ns/jobs", json=_body(), headers=app.headers)
    second = await api.post("/v1/namespaces/ns/jobs", json=_body(), headers=app.headers)

    assert (first.status_code, second.status_code) == (202, 200)
    assert first.json() == second.json()
    assert first.json()["status"] == "queued"
    assert [t.name for t in queue.pending].count(RUN_JOB_TASK) == 1


async def test_post_job_same_key_different_body_is_409_conflict(
    api: httpx.AsyncClient, seed_app: SeedApp
) -> None:
    app = await seed_app("a")
    await api.put("/v1/namespaces/ns", headers=app.headers)
    await api.post("/v1/namespaces/ns/jobs", json=_body(), headers=app.headers)

    response = await api.post(
        "/v1/namespaces/ns/jobs", json=_body(max_tokens=5), headers=app.headers
    )

    assert response.status_code == 409
    assert response.json()["code"] == "idempotency_key_conflict"


async def test_post_job_same_key_in_another_namespace_is_409_conflict(
    api: httpx.AsyncClient, seed_app: SeedApp
) -> None:
    app = await seed_app("a")
    await api.put("/v1/namespaces/one", headers=app.headers)
    await api.put("/v1/namespaces/two", headers=app.headers)
    await api.post("/v1/namespaces/one/jobs", json=_body(), headers=app.headers)

    response = await api.post("/v1/namespaces/two/jobs", json=_body(), headers=app.headers)

    assert response.status_code == 409
    assert response.json()["code"] == "idempotency_key_conflict"


async def test_frozen_namespace_post_returns_409_namespace_frozen(
    api: httpx.AsyncClient, seed_app: SeedApp, queue: InMemoryTaskQueue
) -> None:
    app = await seed_app("a")
    await api.put("/v1/namespaces/ns", headers=app.headers)
    await api.post("/v1/namespaces/ns/freeze", headers=app.headers)

    response = await api.post("/v1/namespaces/ns/jobs", json=_body(), headers=app.headers)

    assert response.status_code == 409
    assert response.json()["code"] == "namespace_frozen"
    assert queue.pending == ()


async def test_post_job_to_other_client_apps_namespace_returns_404(
    api: httpx.AsyncClient, seed_app: SeedApp
) -> None:
    app_a = await seed_app("a")
    app_b = await seed_app("b")
    await api.put("/v1/namespaces/private", headers=app_b.headers)

    response = await api.post("/v1/namespaces/private/jobs", json=_body(), headers=app_a.headers)

    assert response.status_code == 404
    assert response.json()["code"] == "namespace_not_found"


async def test_post_job_with_invalid_input_returns_422_invalid_job_input(
    api: httpx.AsyncClient, seed_app: SeedApp
) -> None:
    app = await seed_app("a")
    await api.put("/v1/namespaces/ns", headers=app.headers)

    response = await api.post(
        "/v1/namespaces/ns/jobs", json=_body(max_tokens=0), headers=app.headers
    )

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_job_input"


async def test_get_job_returns_status_and_usage_of_every_attempt(
    api: httpx.AsyncClient, app_db: Database, seed_app: SeedApp
) -> None:
    app = await seed_app("a")
    await api.put("/v1/namespaces/ns", headers=app.headers)
    posted = await api.post("/v1/namespaces/ns/jobs", json=_body(), headers=app.headers)
    job_id = uuid.UUID(posted.json()["job_id"])
    namespace_id = await _namespace_id(app_db, app.client_app_id, "ns")
    metering = MeteringService(app_db, {ModelRole.GENERATOR: GENERATOR}, "USD")
    for attempt, outcome in ((1, AttemptOutcome.TIMEOUT), (2, AttemptOutcome.SUCCEEDED)):
        ok = outcome is AttemptOutcome.SUCCEEDED
        await metering.recorder_for(JobUsage(namespace_id, job_id, attempt)).record(
            ModelCallUsage(
                call_id=uuid.uuid4(),
                role=ModelRole.GENERATOR,
                model="gen",
                operation=ModelOperation.CHAT,
                attempt=1,
                outcome=outcome,
                input_tokens=1000 if ok else 0,
                output_tokens=500 if ok else 0,
                duration_ms=10,
                status_code=200 if ok else None,
                has_server_usage=ok,
                estimated_input_tokens=None if ok else 40,
            )
        )

    response = await api.get(f"/v1/namespaces/ns/jobs/{job_id}", headers=app.headers)

    assert response.status_code == 200
    body = response.json()
    assert (body["job_id"], body["status"], body["pipeline"]) == (str(job_id), "queued", "echo")
    assert body["output"] is None
    assert body["error"] is None
    assert body["usage"]["model_calls"] == 2
    assert [a["job_attempt"] for a in body["usage"]["by_attempt"]] == [1, 2]
    assert body["usage"]["by_attempt"][1]["cost_micros_by_currency"] == {"USD": 2000}
    assert body["usage"]["input_tokens"] == 1000
    assert body["usage"]["estimated_input_tokens"] == 40
    assert body["usage"]["cost_micros_by_currency"] == {"USD": 2000}
    assert body["usage"]["by_role"][0]["outcome_counts"] == {"succeeded": 1, "timeout": 1}


async def test_get_job_in_other_namespace_returns_404(
    api: httpx.AsyncClient, seed_app: SeedApp
) -> None:
    app = await seed_app("a")
    await api.put("/v1/namespaces/one", headers=app.headers)
    await api.put("/v1/namespaces/two", headers=app.headers)
    posted = await api.post("/v1/namespaces/one/jobs", json=_body(), headers=app.headers)

    response = await api.get(
        f"/v1/namespaces/two/jobs/{posted.json()['job_id']}", headers=app.headers
    )

    assert response.status_code == 404
    assert response.json()["code"] == "job_not_found"


async def test_get_job_of_other_client_apps_namespace_returns_404(
    api: httpx.AsyncClient, seed_app: SeedApp
) -> None:
    app_a = await seed_app("a")
    app_b = await seed_app("b")
    await api.put("/v1/namespaces/shared", headers=app_a.headers)
    await api.put("/v1/namespaces/shared", headers=app_b.headers)
    posted = await api.post("/v1/namespaces/shared/jobs", json=_body(), headers=app_a.headers)

    response = await api.get(
        f"/v1/namespaces/shared/jobs/{posted.json()['job_id']}", headers=app_b.headers
    )

    assert response.status_code == 404
    assert response.json()["code"] == "job_not_found"


async def test_get_job_works_on_a_frozen_namespace(
    api: httpx.AsyncClient, migrated_db: DbUrls, seed_app: SeedApp
) -> None:
    app = await seed_app("a")
    await api.put("/v1/namespaces/ns", headers=app.headers)
    posted = await api.post("/v1/namespaces/ns/jobs", json=_body(), headers=app.headers)
    await api.post("/v1/namespaces/ns/freeze", headers=app.headers)

    response = await api.get(
        f"/v1/namespaces/ns/jobs/{posted.json()['job_id']}", headers=app.headers
    )

    assert response.status_code == 200


async def test_get_job_without_model_calls_reports_zero_usage(
    api: httpx.AsyncClient, app_db: Database, migrated_db: DbUrls, seed_app: SeedApp
) -> None:
    app = await seed_app("a")
    await api.put("/v1/namespaces/ns", headers=app.headers)
    namespace_id = await _namespace_id(app_db, app.client_app_id, "ns")
    async with owner_engine(migrated_db) as eng:
        job_id = await seed_job(eng, app.client_app_id, namespace_id, status="queued")

    response = await api.get(f"/v1/namespaces/ns/jobs/{job_id}", headers=app.headers)

    assert response.status_code == 200
    assert response.json()["usage"] == {
        "model_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "estimated_input_tokens": 0,
        "duration_ms": 0,
        "cost_micros_by_currency": {},
        "by_attempt": [],
        "by_role": [],
    }


async def test_get_cancelled_job_returns_404_namespace_not_found(
    api: httpx.AsyncClient, app_db: Database, migrated_db: DbUrls, seed_app: SeedApp
) -> None:
    app = await seed_app("a")
    await api.put("/v1/namespaces/ns", headers=app.headers)
    namespace_id = await _namespace_id(app_db, app.client_app_id, "ns")
    async with owner_engine(migrated_db) as eng:
        job_id = await seed_job(eng, app.client_app_id, namespace_id, status="cancelled")

    response = await api.get(f"/v1/namespaces/ns/jobs/{job_id}", headers=app.headers)

    assert response.status_code == 404
    assert response.json()["code"] == "namespace_not_found"


async def test_post_job_with_unknown_collection_key_returns_422_invalid_job_input(
    api: httpx.AsyncClient, seed_app: SeedApp
) -> None:
    app = await seed_app("a")
    await api.put("/v1/namespaces/ns", headers=app.headers)

    response = await api.post(
        "/v1/namespaces/ns/jobs",
        json=_body(collection_keys=["ghost"]),
        headers=app.headers,
    )

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_job_input"
    assert response.json()["data"] == {
        "reason": "collection_keys_not_found",
        "collection_keys": ["ghost"],
    }


@pytest.fixture
async def builtin_api(
    app_db: Database, commands: DocumentCommands, queue: InMemoryTaskQueue
) -> AsyncIterator[httpx.AsyncClient]:
    """API wired with the built-in pipelines (``grounded_generation``, ``grounding_check``)."""
    registry = PipelineRegistry.from_distribution("qumind-ai")
    registrations = tuple(registry.get(name) for name in registry.names())
    transport = httpx.ASGITransport(
        app=build_app(app_db, commands, queue, registrations=registrations, embedding_model=MODEL)
    )
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


def _gen_body(
    chunk_ids: list[str], *, key: str = "gen-req-1", collection: str = "handbook"
) -> dict[str, Any]:
    return {
        "pipeline": "grounded_generation",
        "idempotency_key": key,
        "input": {
            "collection_keys": [collection],
            "schema": {
                "type": "object",
                "properties": {"statement": {"type": "string", "maxLength": 300}},
                "required": ["statement"],
            },
            "tasks": [
                {
                    "task_key": "t1",
                    "instruction": "Write one short statement supported by the sources.",
                    "chunk_ids": chunk_ids,
                    "count": 1,
                }
            ],
        },
    }


def _check_body(
    chunk_ids: list[str], *, key: str = "check-req-1", collection: str = "handbook"
) -> dict[str, Any]:
    return {
        "pipeline": "grounding_check",
        "idempotency_key": key,
        "input": {
            "collection_keys": [collection],
            "items": [
                {
                    "item_key": "i1",
                    "claim": "Water boils at 100 degrees Celsius at sea level.",
                    "chunk_ids": chunk_ids,
                }
            ],
        },
    }


async def test_post_grounded_generation_job_returns_202_then_200_on_duplicate(
    builtin_api: httpx.AsyncClient,
    app_db: Database,
    seed_app: SeedApp,
    queue: InMemoryTaskQueue,
) -> None:
    app = await seed_app("a")
    await builtin_api.put("/v1/namespaces/ns", headers=app.headers)
    ns_id = await _namespace_id(app_db, app.client_app_id, "ns")
    col = await make_collection(app_db, ns_id, "handbook")
    doc = await make_document(
        app_db, ns_id, col, "doc-1", ["Water boils at 100 degrees Celsius at sea level."]
    )
    body = _gen_body([str(doc.chunk_ids[0])])

    first = await builtin_api.post("/v1/namespaces/ns/jobs", json=body, headers=app.headers)
    second = await builtin_api.post("/v1/namespaces/ns/jobs", json=body, headers=app.headers)

    assert (first.status_code, second.status_code) == (202, 200)
    assert first.json() == second.json()
    assert first.json()["status"] == "queued"
    assert [t.name for t in queue.pending].count(RUN_JOB_TASK) == 1


@pytest.mark.parametrize("pipeline", ["grounded_generation", "grounding_check"])
async def test_post_job_with_unknown_chunk_returns_422_invalid_job_input(
    builtin_api: httpx.AsyncClient,
    app_db: Database,
    seed_app: SeedApp,
    queue: InMemoryTaskQueue,
    pipeline: str,
) -> None:
    app = await seed_app("a")
    await builtin_api.put("/v1/namespaces/ns", headers=app.headers)
    ns_id = await _namespace_id(app_db, app.client_app_id, "ns")
    await make_collection(app_db, ns_id, "handbook")
    unknown = str(uuid.uuid4())
    body = (
        _gen_body([unknown], key=f"bad-{pipeline}")
        if pipeline == "grounded_generation"
        else _check_body([unknown], key=f"bad-{pipeline}")
    )

    response = await builtin_api.post("/v1/namespaces/ns/jobs", json=body, headers=app.headers)

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_job_input"
    assert response.json()["data"] == {"reason": "chunk_not_found", "chunk_ids": [unknown]}
    assert queue.pending == ()


async def test_frozen_namespace_rejects_both_pipelines(
    builtin_api: httpx.AsyncClient,
    app_db: Database,
    seed_app: SeedApp,
    queue: InMemoryTaskQueue,
) -> None:
    app = await seed_app("a")
    await builtin_api.put("/v1/namespaces/ns", headers=app.headers)
    ns_id = await _namespace_id(app_db, app.client_app_id, "ns")
    col = await make_collection(app_db, ns_id, "handbook")
    doc = await make_document(
        app_db, ns_id, col, "doc-1", ["Water boils at 100 degrees Celsius at sea level."]
    )
    chunk = [str(doc.chunk_ids[0])]
    await builtin_api.post("/v1/namespaces/ns/freeze", headers=app.headers)

    gen = await builtin_api.post(
        "/v1/namespaces/ns/jobs", json=_gen_body(chunk, key="frozen-gen"), headers=app.headers
    )
    check = await builtin_api.post(
        "/v1/namespaces/ns/jobs", json=_check_body(chunk, key="frozen-check"), headers=app.headers
    )

    assert (gen.status_code, check.status_code) == (409, 409)
    assert gen.json()["code"] == "namespace_frozen"
    assert check.json()["code"] == "namespace_frozen"
    assert queue.pending == ()
