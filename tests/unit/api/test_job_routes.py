"""Job routes boundary behavior with a fake job layer (plan P1-42)."""

import uuid
from typing import Annotated, Any, Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field

from qumind.core.jobs.errors import CollectionKeysEmpty, CollectionKeysNotFound
from qumind.core.jobs.pipeline import PipelineContext, PipelineRegistration
from qumind.core.jobs.registry import PipelineRegistry
from qumind.pipelines.grounded_generation.pipeline import REGISTRATION as GENERATION
from qumind.pipelines.grounded_generation.schemas import GroundedGenerationInput
from tests.fakes.echo_pipeline import ECHO_PIPELINE
from tests.unit.api.conftest import VALID_KEY, ClientFactory, FakeJobs

HEADERS = {"Authorization": f"Bearer {VALID_KEY}"}
URL = "/v1/namespaces/ns/jobs"
COLLECTION = "5b1c0a0e-6d0f-4a9b-9a53-0c7d6a2f3e11"


class _PingInput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    note: str


class _PingOutput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


async def _run_ping(ctx: PipelineContext, job_input: _PingInput) -> _PingOutput:
    return _PingOutput()


PING_PIPELINE = PipelineRegistration(
    name="ping", input_schema=_PingInput, output_schema=_PingOutput, run=_run_ping
)


def _body(key: str = "req-1", **overrides: Any) -> dict[str, Any]:
    job_input = {"collection_ids": [COLLECTION], "embedding_model": "embed-v1"} | overrides
    return {"pipeline": "echo", "idempotency_key": key, "input": job_input}


def _jobs(make_client: ClientFactory) -> FakeJobs:
    jobs: FakeJobs = make_client.app.state.jobs  # type: ignore[attr-defined]
    return jobs


async def test_post_job_returns_202_then_200_on_duplicate(make_client: ClientFactory) -> None:
    client = make_client()

    first = await client.post(URL, json=_body(), headers=HEADERS)
    second = await client.post(URL, json=_body(), headers=HEADERS)

    assert first.status_code == 202
    assert second.status_code == 200
    assert first.json() == {"job_id": first.json()["job_id"], "status": "queued"}
    assert second.json()["job_id"] == first.json()["job_id"]


async def test_post_job_passes_normalized_input_to_the_job_layer(
    make_client: ClientFactory,
) -> None:
    client = make_client()

    await client.post(URL, json=_body(), headers=HEADERS)

    ((name, args),) = _jobs(make_client).calls
    assert name == "submit"
    assert args[:3] == ("ns", "echo", "req-1")
    assert args[3] == {
        "collection_ids": [COLLECTION],
        "embedding_model": "embed-v1",
        "max_tokens": 4000,
        "collection_keys": [],
    }


async def test_post_job_with_same_key_and_different_body_returns_409_conflict(
    make_client: ClientFactory,
) -> None:
    client = make_client()
    await client.post(URL, json=_body(), headers=HEADERS)

    response = await client.post(URL, json=_body(max_tokens=10), headers=HEADERS)

    assert response.status_code == 409
    assert response.json()["code"] == "idempotency_key_conflict"


async def test_frozen_namespace_post_returns_409_namespace_frozen(
    make_client: ClientFactory,
) -> None:
    client = make_client()
    _jobs(make_client).frozen.add("ns")

    response = await client.post(URL, json=_body(), headers=HEADERS)

    assert response.status_code == 409
    assert response.json()["code"] == "namespace_frozen"


async def test_post_job_to_unknown_namespace_returns_404(make_client: ClientFactory) -> None:
    client = make_client()
    _jobs(make_client).missing_namespaces.add("ns")

    response = await client.post(URL, json=_body(), headers=HEADERS)

    assert response.status_code == 404
    assert response.json()["code"] == "namespace_not_found"


async def test_post_job_with_input_value_error_returns_422_invalid_job_input(
    make_client: ClientFactory,
) -> None:
    client = make_client()

    response = await client.post(URL, json=_body(max_tokens=0), headers=HEADERS)

    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "invalid_job_input"
    assert body["data"]["reason"] == "input_schema_invalid"
    assert body["data"]["errors"][0]["loc"][-1] == "max_tokens"
    assert _jobs(make_client).calls == []


async def test_post_job_with_unknown_pipeline_returns_404_unknown_pipeline(
    make_client: ClientFactory,
) -> None:
    client = make_client()

    response = await client.post(
        URL, json={"pipeline": "nope", "idempotency_key": "k", "input": {}}, headers=HEADERS
    )

    assert response.status_code == 404
    assert response.json()["code"] == "unknown_pipeline"


@pytest.mark.parametrize(
    "body",
    [
        {"pipeline": "echo", "input": {}},
        {"idempotency_key": "k", "input": {}},
        {"pipeline": "echo", "idempotency_key": "", "input": {}},
        {"pipeline": "echo", "idempotency_key": "k"},
        {"pipeline": "echo", "idempotency_key": "k", "input": {}, "extra": 1},
    ],
)
async def test_post_job_with_malformed_envelope_returns_422_validation_error(
    make_client: ClientFactory, body: dict[str, Any]
) -> None:
    client = make_client()

    response = await client.post(URL, json=body, headers=HEADERS)

    assert response.status_code == 422
    assert response.json()["code"] in {"validation_error", "invalid_job_input"}


async def test_post_job_requires_a_valid_api_key(make_client: ClientFactory) -> None:
    client = make_client()

    response = await client.post(URL, json=_body())

    assert response.status_code == 401


async def test_post_job_routes_to_the_matching_variant_of_several_pipelines(
    make_client: ClientFactory,
) -> None:
    registry = PipelineRegistry()
    registry.register(ECHO_PIPELINE)
    registry.register(PING_PIPELINE)
    client = make_client(registry=registry)

    ok = await client.post(
        URL,
        json={"pipeline": "ping", "idempotency_key": "p", "input": {"note": "x"}},
        headers=HEADERS,
    )
    bad = await client.post(
        URL,
        json={"pipeline": "ping", "idempotency_key": "q", "input": {"note": 1}},
        headers=HEADERS,
    )
    unknown = await client.post(
        URL, json={"pipeline": "nope", "idempotency_key": "r", "input": {}}, headers=HEADERS
    )

    assert ok.status_code == 202
    assert bad.status_code == 422
    assert bad.json()["code"] == "invalid_job_input"
    assert unknown.status_code == 404


async def test_post_job_with_empty_registry_returns_404_unknown_pipeline(
    make_client: ClientFactory,
) -> None:
    client = make_client(registry=PipelineRegistry())
    _jobs(make_client).unknown_pipelines.add("echo")

    response = await client.post(
        URL, json={"pipeline": "echo", "idempotency_key": "k", "input": {}}, headers=HEADERS
    )

    assert response.status_code == 404
    assert response.json()["code"] == "unknown_pipeline"


async def test_get_job_returns_status_and_usage_summary(make_client: ClientFactory) -> None:
    client = make_client()
    posted = await client.post(URL, json=_body(), headers=HEADERS)

    response = await client.get(f"{URL}/{posted.json()['job_id']}", headers=HEADERS)

    assert response.status_code == 200
    body = response.json()
    assert body["job_id"] == posted.json()["job_id"]
    assert body["pipeline"] == "echo"
    assert body["status"] == "queued"
    assert body["output"] is None
    assert body["error"] is None
    assert body["usage"]["model_calls"] == 2
    assert "attempts" not in body["usage"]
    assert body["usage"]["cost_micros_by_currency"] == {"USD": 1234}
    assert body["usage"]["by_role"][0]["model_calls"] == 2
    assert body["usage"]["by_role"][0]["outcome_counts"] == {"succeeded": 1, "timeout": 1}
    assert [a["job_attempt"] for a in body["usage"]["by_attempt"]] == [1, 2]
    assert body["usage"]["by_attempt"][1]["cost_micros_by_currency"] == {"USD": 1234}


async def test_get_job_in_other_namespace_returns_404(make_client: ClientFactory) -> None:
    client = make_client()
    posted = await client.post(URL, json=_body(), headers=HEADERS)

    response = await client.get(
        f"/v1/namespaces/other/jobs/{posted.json()['job_id']}", headers=HEADERS
    )

    assert response.status_code == 404
    assert response.json()["code"] == "job_not_found"


async def test_get_unknown_job_returns_404(make_client: ClientFactory) -> None:
    client = make_client()

    response = await client.get(f"{URL}/{uuid.uuid4()}", headers=HEADERS)

    assert response.status_code == 404


async def test_get_job_with_malformed_id_returns_422(make_client: ClientFactory) -> None:
    client = make_client()

    response = await client.get(f"{URL}/not-a-uuid", headers=HEADERS)

    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"


class _Circle(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["circle"]
    radius: int


class _Square(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["square"]
    side: int


class _ShapeInput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    shape: Annotated[_Circle | _Square, Field(discriminator="kind")]
    pipeline: Literal["fast"] = "fast"


async def _run_shape(ctx: PipelineContext, job_input: _ShapeInput) -> _PingOutput:
    return _PingOutput()


SHAPE_PIPELINE = PipelineRegistration(
    name="shape", input_schema=_ShapeInput, output_schema=_PingOutput, run=_run_shape
)


@pytest.mark.parametrize("several", [True, False])
@pytest.mark.parametrize(
    "bad_input",
    [
        {"shape": {"kind": "hexagon"}},
        {"shape": {"kind": "circle", "radius": 1}, "pipeline": "slow"},
    ],
)
async def test_nested_union_or_literal_error_inside_input_stays_invalid_job_input(
    make_client: ClientFactory, several: bool, bad_input: dict[str, Any]
) -> None:
    registry = PipelineRegistry()
    registry.register(SHAPE_PIPELINE)
    if several:
        registry.register(PING_PIPELINE)
    client = make_client(registry=registry)

    response = await client.post(
        URL, json={"pipeline": "shape", "idempotency_key": "s", "input": bad_input}, headers=HEADERS
    )

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_job_input"
    assert response.json()["data"]["reason"] == "input_schema_invalid"


async def test_get_job_with_unexpected_extra_key_in_stored_error_does_not_fail(
    make_client: ClientFactory,
) -> None:
    client = make_client()
    posted = await client.post(URL, json=_body(), headers=HEADERS)
    job_id = uuid.UUID(posted.json()["job_id"])
    _jobs(make_client).stored_errors[job_id] = {
        "code": "internal_error",
        "message": "It failed",
        "data": {"reason": "x"},
        "debug": "leaky",
    }

    response = await client.get(f"{URL}/{job_id}", headers=HEADERS)

    assert response.status_code == 200
    assert response.json()["error"] == {
        "code": "internal_error",
        "message": "It failed",
        "data": {"reason": "x"},
    }


async def test_get_job_error_without_data_reports_null_data(make_client: ClientFactory) -> None:
    client = make_client()
    posted = await client.post(URL, json=_body(), headers=HEADERS)
    job_id = uuid.UUID(posted.json()["job_id"])
    _jobs(make_client).stored_errors[job_id] = {"code": "job_timeout", "message": "Too slow"}

    response = await client.get(f"{URL}/{job_id}", headers=HEADERS)

    assert response.json()["error"]["data"] is None


async def test_collection_keys_not_found_maps_to_422_invalid_job_input(
    make_client: ClientFactory,
) -> None:
    client = make_client()
    _jobs(make_client).submit_error = CollectionKeysNotFound(["ghost"])

    response = await client.post(URL, json=_body(), headers=HEADERS)

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_job_input"
    assert response.json()["data"] == {
        "reason": "collection_keys_not_found",
        "collection_keys": ["ghost"],
    }


async def test_collection_keys_empty_maps_to_422_invalid_job_input(
    make_client: ClientFactory,
) -> None:
    client = make_client()
    _jobs(make_client).submit_error = CollectionKeysEmpty()

    response = await client.post(URL, json=_body(), headers=HEADERS)

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_job_input"
    assert response.json()["data"] == {"reason": "collection_keys_empty", "collection_keys": []}


async def test_job_route_stores_schema_under_its_public_name(make_client: ClientFactory) -> None:
    # Arrange: grounded_generation is not in the entry points yet, so register it explicitly.
    registry = PipelineRegistry()
    registry.register(GENERATION)
    client = make_client(registry=registry)
    schema = {"type": "object", "properties": {"statement": {"type": "string"}}}
    body = {
        "pipeline": "grounded_generation",
        "idempotency_key": "gen-1",
        "input": {
            "collection_keys": ["handbook"],
            "schema": schema,
            "tasks": [
                {
                    "task_key": "t1",
                    "instruction": "Write one.",
                    "chunk_ids": [COLLECTION],
                    "count": 1,
                }
            ],
        },
    }

    # Act
    first = await client.post(URL, json=body, headers=HEADERS)
    second = await client.post(URL, json=body, headers=HEADERS)

    # Assert: the route's dump of the parent request keeps the nested alias ...
    assert (first.status_code, second.status_code) == (202, 200)
    assert second.json()["job_id"] == first.json()["job_id"]
    [(stored, _)] = _jobs(make_client).jobs.values()
    assert stored.input["schema"] == schema
    assert "output_schema" not in stored.input
    # ... and so does the job service's normalized copy, which is what the database holds.
    normalized = GroundedGenerationInput.model_validate(stored.input).model_dump(mode="json")
    assert normalized == stored.input
