"""The committed OpenAPI document is the contract; an unintended diff fails."""

import json

from qumind.api.openapi_export import SNAPSHOT_PATH, build_openapi
from qumind.core.jobs.registry import PipelineRegistry
from tests.fakes.echo_pipeline import ECHO_PIPELINE
from tests.unit.api.test_job_routes import PING_PIPELINE


def test_openapi_matches_committed_snapshot() -> None:
    committed = json.loads(SNAPSHOT_PATH.read_text())

    assert build_openapi() == committed, (
        "OpenAPI changed; run `uv run python -m qumind.api.openapi_export` and review the diff"
    )


def test_every_v1_operation_documents_summary_description_and_error_envelope() -> None:
    spec = build_openapi()

    operations = [
        (path, method, op)
        for path, item in spec["paths"].items()
        if path.startswith("/v1/")
        for method, op in item.items()
    ]

    assert operations
    for path, method, op in operations:
        where = f"{method.upper()} {path}"
        assert op.get("summary"), where
        assert len(op.get("description", "")) > 80, where
        assert "401" in op["responses"], where
        for code, response in op["responses"].items():
            if code.startswith("2"):
                continue  # success responses; 204 has no body
            ref = response["content"]["application/json"]["schema"]["$ref"]
            assert ref.endswith("/ErrorEnvelope"), f"{where} {code}"


def test_every_schema_field_has_description() -> None:
    spec = build_openapi()

    missing = [
        f"{name}.{prop}"
        for name, schema in spec["components"]["schemas"].items()
        for prop, value in schema.get("properties", {}).items()
        if "description" not in value
    ]

    assert missing == []


def test_openapi_shows_one_discriminated_variant_per_injected_pipeline() -> None:
    registry = PipelineRegistry()
    registry.register(ECHO_PIPELINE)
    registry.register(PING_PIPELINE)

    spec = build_openapi(registry)

    post = spec["paths"]["/v1/namespaces/{namespace}/jobs"]["post"]
    body = post["requestBody"]["content"]["application/json"]["schema"]
    assert body["discriminator"]["propertyName"] == "pipeline"
    assert set(body["discriminator"]["mapping"]) == {"echo", "ping"}


def test_openapi_is_independent_of_installed_entry_points() -> None:
    assert build_openapi(PipelineRegistry()) == build_openapi(PipelineRegistry())


def test_job_status_never_exposes_cancelled() -> None:
    schemas = build_openapi()["components"]["schemas"]

    assert schemas["JobStatusName"]["enum"] == ["queued", "running", "succeeded", "failed"]
    for name in ("JobResponse", "JobAcceptedResponse"):
        ref = schemas[name]["properties"]["status"]["$ref"]
        assert ref.endswith("/JobStatusName")


def test_get_job_documents_no_namespace_purging_conflict() -> None:
    spec = build_openapi()

    get = spec["paths"]["/v1/namespaces/{namespace}/jobs/{job_id}"]["get"]
    assert "409" not in get["responses"]
    assert "purging" not in get["description"] + get["summary"]


JOB_SCHEMAS = {"JobResponse", "JobAcceptedResponse", "JobErrorResponse"}


def test_every_job_field_has_examples() -> None:
    spec = build_openapi(_registry_with_echo())

    missing = [
        f"{name}.{prop}"
        for name, schema in spec["components"]["schemas"].items()
        if name in JOB_SCHEMAS or name.endswith(("JobRequest", "Report"))
        for prop, value in schema.get("properties", {}).items()
        if "examples" not in value and "example" not in value
    ]

    assert missing == []


def _registry_with_echo() -> PipelineRegistry:
    registry = PipelineRegistry()
    registry.register(ECHO_PIPELINE)
    return registry


# Namespace-level writes (PUT/DELETE/freeze/unfreeze) never take the document write fence.
_NAMESPACE_LEVEL_PATHS = {
    "/v1/namespaces/{namespace}",
    "/v1/namespaces/{namespace}/freeze",
    "/v1/namespaces/{namespace}/unfreeze",
}


# Sync POST routes that write no client resource (similarity metering drops silently on purge):
# neither takes a client-facing write fence nor returns 409 namespace_purging.
_NON_FENCED_POST_PATHS = {
    "/v1/namespaces/{namespace}/retrievals",
    "/v1/namespaces/{namespace}/similarity/pairs",
}


def test_every_fenced_write_route_documents_409_namespace_purging() -> None:
    spec = build_openapi()

    writes = [
        (path, method, op)
        for path, item in spec["paths"].items()
        if path.startswith("/v1/namespaces/{namespace}/")
        and path not in _NAMESPACE_LEVEL_PATHS | _NON_FENCED_POST_PATHS
        for method, op in item.items()
        if method != "get"
    ]

    assert any(path.endswith("/files/fetch") for path, _, _ in writes)
    for path, method, op in writes:
        description = op["responses"].get("409", {}).get("description", "")
        assert "namespace_purging" in description, f"{method.upper()} {path}"
