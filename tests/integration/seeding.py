"""Seed helpers for integration tests. Rows are written as ``qumind_owner``.

``FORCE ROW LEVEL SECURITY`` binds the owner too, so namespaced inserts set the transaction
context a real writer would carry. Reusable by later tasks (add a ``seed_*`` per table).
"""

import json
import uuid
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any

from pydantic import SecretStr
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from qumind.core.db.engine import create_engine
from tests.support.postgres import DbUrls


@asynccontextmanager
async def owner_engine(urls: DbUrls) -> AsyncIterator[AsyncEngine]:
    engine = create_engine(SecretStr(urls.owner), pool_size=1)
    try:
        yield engine
    finally:
        await engine.dispose()


async def seed_client_app(engine: AsyncEngine, name: str = "app") -> uuid.UUID:
    async with engine.begin() as conn:
        return (
            await conn.execute(
                text("INSERT INTO client_app (name) VALUES (:n) RETURNING id"), {"n": name}
            )
        ).scalar_one()


async def seed_api_key(engine: AsyncEngine, client_app_id: uuid.UUID, key_hash: bytes) -> uuid.UUID:
    async with engine.begin() as conn:
        return (
            await conn.execute(
                text(
                    "INSERT INTO api_key (client_app_id, key_hash, key_prefix) "
                    "VALUES (:c, :h, 'qmk_test') RETURNING id"
                ),
                {"c": client_app_id, "h": key_hash},
            )
        ).scalar_one()


async def seed_namespace(
    engine: AsyncEngine, client_app_id: uuid.UUID, external_key: str = "ns"
) -> uuid.UUID:
    async with engine.begin() as conn:
        await conn.execute(
            text("SELECT set_config('app.client_app_id', :c, true)"), {"c": str(client_app_id)}
        )
        return (
            await conn.execute(
                text(
                    "INSERT INTO namespace (client_app_id, external_key) "
                    "VALUES (:c, :k) RETURNING id"
                ),
                {"c": client_app_id, "k": external_key},
            )
        ).scalar_one()


async def set_namespace_status(
    engine: AsyncEngine, client_app_id: uuid.UUID, namespace_id: uuid.UUID, status: str
) -> None:
    """Force a status (e.g. ``purging``) as the owner, under the client-app context."""
    async with engine.begin() as conn:
        await conn.execute(
            text("SELECT set_config('app.client_app_id', :c, true)"), {"c": str(client_app_id)}
        )
        await conn.execute(
            text("UPDATE namespace SET status = :s WHERE id = :i"), {"s": status, "i": namespace_id}
        )


async def seed_job(
    engine: AsyncEngine,
    client_app_id: uuid.UUID,
    namespace_id: uuid.UUID,
    *,
    idempotency_key: str | None = None,
    status: str = "queued",
    pipeline: str = "echo",
    job_input: Mapping[str, Any] | None = None,
) -> uuid.UUID:
    """Insert a ``job`` row as the owner under the namespace context (FORCE RLS)."""
    async with engine.begin() as conn:
        await conn.execute(
            text("SELECT set_config('app.namespace_id', :n, true)"), {"n": str(namespace_id)}
        )
        return (
            await conn.execute(
                text(
                    "INSERT INTO job (namespace_id, client_app_id, pipeline, idempotency_key, "
                    "request_fingerprint, status, input) "
                    "VALUES (:n, :c, :p, :k, 'fp', :s, CAST(:i AS jsonb)) RETURNING id"
                ),
                {
                    "n": namespace_id,
                    "c": client_app_id,
                    "p": pipeline,
                    "k": idempotency_key or str(uuid.uuid4()),
                    "s": status,
                    "i": json.dumps(dict(job_input or {})),
                },
            )
        ).scalar_one()
