"""Seeding and counting helpers for the namespace purge tests (owner role, FORCE RLS aware)."""

import asyncio
import uuid

from pydantic import SecretStr
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from qumind.core.db.engine import create_engine
from qumind.core.documents.storage import storage_prefix
from qumind.core.tenancy.purge import PURGE_TABLES
from tests.fakes.file_store import FakeFileStore
from tests.integration.seeding import owner_engine, seed_job
from tests.support.postgres import DbUrls

_LOCK_WAIT_ATTEMPTS = 200
_LOCK_POLL_S = 0.05
VECTOR = "[" + ",".join(["0"] * 1024) + "]"


async def set_ns(conn: AsyncConnection, ns: uuid.UUID) -> None:
    await conn.execute(text("SELECT set_config('app.namespace_id', :n, true)"), {"n": str(ns)})


async def seed_every_table(
    urls: DbUrls, app: uuid.UUID, ns: uuid.UUID, files: FakeFileStore | None = None
) -> uuid.UUID:
    """One row in every purge table for ``ns`` (and one stored file); returns the job id."""
    async with owner_engine(urls) as eng:
        job = await seed_job(eng, app, ns)
        async with eng.begin() as conn:
            await set_ns(conn, ns)
            params = {"ns": ns, "job": job, "vec": VECTOR}
            coll = (
                await conn.execute(
                    text(
                        "INSERT INTO collection (namespace_id, external_key) "
                        "VALUES (:ns, 'c') RETURNING id"
                    ),
                    params,
                )
            ).scalar_one()
            doc = (
                await conn.execute(
                    text(
                        "INSERT INTO document (namespace_id, collection_id, external_key) "
                        "VALUES (:ns, :c, 'd') RETURNING id"
                    ),
                    {**params, "c": coll},
                )
            ).scalar_one()
            key = f"{storage_prefix(app, ns)}/{coll}/{doc}/f"
            await conn.execute(
                text(
                    "INSERT INTO document_file (namespace_id, document_id, origin, storage_key, "
                    "mime_type, size_bytes, content_hash, status) "
                    "VALUES (:ns, :d, 'inline', :key, 'text/plain', 1, 'h', 'stored')"
                ),
                {**params, "d": doc, "key": key},
            )
            chunk = (
                await conn.execute(
                    text(
                        "INSERT INTO chunk (namespace_id, collection_id, document_id, "
                        "content_hash, ordinal, text, token_count, embedding, embedding_model) "
                        "VALUES (:ns, :c, :d, 'h', 0, 't', 1, CAST(:vec AS vector), 'm') "
                        "RETURNING id"
                    ),
                    {**params, "c": coll, "d": doc},
                )
            ).scalar_one()
            topic = (
                await conn.execute(
                    text(
                        "INSERT INTO topic (namespace_id, collection_id, label, description, "
                        "embedding, embedding_model) "
                        "VALUES (:ns, :c, 't1', 'x', CAST(:vec AS vector), 'm') RETURNING id"
                    ),
                    {**params, "c": coll},
                )
            ).scalar_one()
            await conn.execute(
                text(
                    "INSERT INTO topic_chunk (topic_id, chunk_id, namespace_id, weight) "
                    "VALUES (:t, :ch, :ns, 1)"
                ),
                {**params, "t": topic, "ch": chunk},
            )
            await conn.execute(
                text(
                    "INSERT INTO topic_alias (old_topic_id, namespace_id, canonical_topic_id) "
                    "VALUES (gen_random_uuid(), :ns, :t)"
                ),
                {**params, "t": topic},
            )
            await conn.execute(
                text(
                    "INSERT INTO storage_deletion (namespace_id, storage_prefix) VALUES (:ns, 'p')"
                ),
                params,
            )
            await conn.execute(
                text("INSERT INTO webhook_delivery (namespace_id, job_id) VALUES (:ns, :job)"),
                params,
            )
            await conn.execute(
                text(
                    "INSERT INTO usage_event (namespace_id, source, job_id, job_attempt, role, "
                    "model, input_tokens, output_tokens, duration_ms, cost_micros, currency, "
                    "outcome, has_server_usage) VALUES (:ns, 'job', :job, 1, 'generator', 'm', "
                    "1, 2, 3, 4, 'USD', 'succeeded', true)"
                ),
                params,
            )
    if files is not None:
        files.objects[key] = b"payload"
    return job


async def count_rows(urls: DbUrls, ns: uuid.UUID, table: str) -> int:
    async with owner_engine(urls) as eng, eng.begin() as conn:
        await set_ns(conn, ns)
        # table names are module constants, never input
        return int((await conn.execute(text(f"SELECT count(*) FROM {table}"))).scalar_one())  # noqa: S608


async def count_all(urls: DbUrls, ns: uuid.UUID) -> dict[str, int]:
    return {table: await count_rows(urls, ns, table) for table in PURGE_TABLES}


async def namespace_exists(urls: DbUrls, app: uuid.UUID, ns: uuid.UUID) -> bool:
    async with owner_engine(urls) as eng, eng.begin() as conn:
        await conn.execute(
            text("SELECT set_config('app.client_app_id', :c, true)"), {"c": str(app)}
        )
        found = await conn.execute(text("SELECT 1 FROM namespace WHERE id = :i"), {"i": ns})
        return found.first() is not None


async def wait_for_lock_waiters(urls: DbUrls, expected: int) -> None:
    """Block until ``expected`` sessions wait on a lock (any role: needs the superuser view)."""
    engine = create_engine(SecretStr(urls.superuser), pool_size=1)
    try:
        for _ in range(_LOCK_WAIT_ATTEMPTS):
            async with engine.connect() as conn:
                waiting = (
                    await conn.execute(
                        text(
                            "SELECT count(*) FROM pg_stat_activity "
                            "WHERE wait_event_type = 'Lock' AND datname = current_database()"
                        )
                    )
                ).scalar_one()
            if waiting >= expected:
                return
            await asyncio.sleep(_LOCK_POLL_S)
    finally:
        await engine.dispose()
    msg = f"expected {expected} lock waiters"
    raise AssertionError(msg)
