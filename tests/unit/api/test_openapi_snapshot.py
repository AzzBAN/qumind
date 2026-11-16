"""The committed OpenAPI document is the contract; an unintended diff fails."""

import json

from qumind.api.openapi_export import SNAPSHOT_PATH, build_openapi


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
