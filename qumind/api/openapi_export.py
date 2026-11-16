"""Generate or check the committed OpenAPI snapshot (``docs/openapi/v1.json``).

Run ``python -m qumind.api.openapi_export`` to rewrite it, or ``--check`` (used in CI) to
fail when the app's generated spec differs from the committed file.
"""

import argparse
import json
import sys
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from qumind.api.app import create_app
from qumind.core.auth.schemas import ClientApp
from qumind.core.config import Env, Settings
from qumind.core.documents.schemas import (
    CollectionRead,
    CollectionUpsert,
    DocumentUpsert,
    DocumentUpsertResult,
)
from qumind.core.ingestion.reads import CollectionStatusRead
from qumind.core.tenancy.schemas import NamespaceRead
from qumind.core.topics.listing import DEFAULT_PAGE_SIZE, TopicPage

SNAPSHOT_PATH = Path(__file__).resolve().parents[2] / "docs" / "openapi" / "v1.json"
_PLACEHOLDER = SecretStr("openapi-export-placeholder")


class _Unused:
    """Collaborator stand-in: the export never serves a request."""

    async def resolve_api_key(self, raw_key: str) -> ClientApp:
        raise NotImplementedError

    async def put(self, client_app_id: uuid.UUID, external_key: str) -> NamespaceRead:
        raise NotImplementedError

    async def freeze(self, client_app_id: uuid.UUID, external_key: str) -> NamespaceRead:
        raise NotImplementedError

    async def unfreeze(self, client_app_id: uuid.UUID, external_key: str) -> NamespaceRead:
        raise NotImplementedError

    async def put_collection(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        collection_key: str,
        data: CollectionUpsert,
    ) -> CollectionRead:
        raise NotImplementedError

    async def delete_collection(
        self, client_app_id: uuid.UUID, namespace_key: str, collection_key: str
    ) -> None:
        raise NotImplementedError

    async def put_document(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        collection_key: str,
        document_key: str,
        data: DocumentUpsert,
    ) -> DocumentUpsertResult:
        raise NotImplementedError

    async def attach_file(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        collection_key: str,
        document_key: str,
        *,
        data: bytes,
        content_type: str,
    ) -> DocumentUpsertResult:
        raise NotImplementedError

    async def request_fetch(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        collection_key: str,
        document_key: str,
        url: str,
    ) -> DocumentUpsertResult:
        raise NotImplementedError

    async def delete_document(
        self, client_app_id: uuid.UUID, namespace_key: str, collection_key: str, document_key: str
    ) -> None:
        raise NotImplementedError

    async def collection_status(
        self, client_app_id: uuid.UUID, namespace_key: str, collection_key: str
    ) -> CollectionStatusRead:
        raise NotImplementedError

    async def list_topics(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        collection_key: str,
        *,
        cursor: str | None = None,
        limit: int = DEFAULT_PAGE_SIZE,
    ) -> TopicPage:
        raise NotImplementedError


def build_openapi() -> dict[str, Any]:
    """The spec of the real app, built without any environment, database, or network."""
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]  # pydantic-settings init kwarg
        env=Env.TEST,
        database_url=_PLACEHOLDER,
        admin_database_url=_PLACEHOLDER,
        redis_url=_PLACEHOLDER,
        api_key_pepper=_PLACEHOLDER,
        secret_encryption_key=_PLACEHOLDER,
    )
    app = create_app(
        settings,
        auth=_Unused(),
        readiness=[],
        namespaces=_Unused(),
        documents=_Unused(),
        reads=_Unused(),
    )
    spec: dict[str, Any] = json.loads(json.dumps(app.openapi()))
    return spec


def render(spec: dict[str, Any]) -> str:
    return json.dumps(spec, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export or check the OpenAPI snapshot")
    parser.add_argument("--check", action="store_true", help="fail if the snapshot is stale")
    args = parser.parse_args(argv)
    rendered = render(build_openapi())
    if args.check:
        current = SNAPSHOT_PATH.read_text() if SNAPSHOT_PATH.exists() else ""
        if current != rendered:
            sys.stderr.write(
                f"{SNAPSHOT_PATH} is stale; run `uv run python -m qumind.api.openapi_export`\n"
            )
            return 1
        return 0
    SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_PATH.write_text(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
