"""Generate or check the committed webhook payload schema (``docs/webhooks/v1.json``).

Run ``python -m qumind.core.jobs.webhook_export`` to rewrite it, or ``--check`` (CI) to fail
when it is stale. An unintended diff is a breaking-change review, like the OpenAPI snapshot.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Union

from pydantic import Field, create_model

from qumind.core.jobs.registry import PipelineRegistry
from qumind.core.jobs.webhook_schemas import WebhookPayloadV1

__all__ = ["DISTRIBUTION", "SNAPSHOT_PATH", "build_schema", "main", "render"]

DISTRIBUTION = "qumind-ai"
SNAPSHOT_PATH = Path(__file__).resolve().parents[3] / "docs" / "webhooks" / "v1.json"
_SCHEMA_ID = "https://qumind.invalid/webhooks/v1.json"  # an identifier, never fetched


def _open(node: Any) -> Any:  # noqa: ANN401  # recursive walk over JSON
    """Drop ``additionalProperties: false``: receivers must ignore unknown fields, because v1
    only ever gains optional fields. Qumind itself still builds payloads with ``extra=forbid``."""
    if isinstance(node, dict):
        return {
            key: _open(value)
            for key, value in node.items()
            if not (key == "additionalProperties" and value is False)
        }
    if isinstance(node, list):
        return [_open(item) for item in node]
    return node


def _schema_model(pipelines: PipelineRegistry) -> type[WebhookPayloadV1]:
    outputs = [pipelines.get(name).output_schema for name in pipelines.names()]
    if not outputs:
        return WebhookPayloadV1
    output_field = WebhookPayloadV1.model_fields["output"]
    output_type: Any = Union[*outputs, dict[str, Any], None]
    return create_model(
        "WebhookPayloadV1",
        __base__=WebhookPayloadV1,
        __doc__=WebhookPayloadV1.__doc__,
        output=(output_type, Field(description=output_field.description)),
    )


def build_schema(pipelines: PipelineRegistry | None = None) -> dict[str, Any]:
    registry = (
        pipelines if pipelines is not None else PipelineRegistry.from_distribution(DISTRIBUTION)
    )
    model = _schema_model(registry)
    schema: dict[str, Any] = _open(model.model_json_schema(mode="serialization"))
    return {"$id": _SCHEMA_ID, **schema}


def render(schema: dict[str, Any]) -> str:
    return json.dumps(schema, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Export or check the webhook schema snapshot")
    parser.add_argument("--check", action="store_true", help="fail if the snapshot is stale")
    rendered = render(build_schema())
    if parser.parse_args().check:
        current = SNAPSHOT_PATH.read_text() if SNAPSHOT_PATH.exists() else ""
        if current != rendered:
            command = "uv run python -m qumind.core.jobs.webhook_export"
            sys.stderr.write(f"{SNAPSHOT_PATH} is stale; run `{command}`\n")
            raise SystemExit(1)
        return
    SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_PATH.write_text(rendered)


if __name__ == "__main__":
    main()
