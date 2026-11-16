"""Migration 0006: fetch sources on ``document_file`` (spec D29, plan P1-30b)."""

import asyncio
import re
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, IntegrityError

from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from tests.integration.conftest import ROOT, DbUrls, alembic_head, upgrade_head
from tests.integration.seeding import owner_engine, seed_client_app, seed_namespace

pytestmark = pytest.mark.integration

_FETCH_URL = "https://example.com/a.pdf"
_DOWNGRADE_ERROR = re.escape(
    "cannot downgrade 0006: document_file still has fetch rows (delete them first)"
)
_STORED = {"mime": "'text/plain'", "size": "1", "hash": "'h'"}
_UNSET = {"mime": "NULL", "size": "NULL", "hash": "NULL"}


def _downgrade_to(owner_url: str, revision: str) -> None:
    cfg = Config(str(Path(ROOT) / "alembic.ini"))
    cfg.attributes["database_url"] = owner_url
    command.downgrade(cfg, revision)


@pytest.fixture
async def world(migrated_db: DbUrls) -> dict[str, uuid.UUID]:
    async with owner_engine(migrated_db) as eng:
        app = await seed_client_app(eng, "fetch")
        return {
            "ns_a": await seed_namespace(eng, app, "a"),
            "ns_b": await seed_namespace(eng, app, "b"),
        }


@pytest.fixture
async def document(app_db: Database, world: dict[str, uuid.UUID]) -> AsyncIterator[uuid.UUID]:
    ns = world["ns_a"]
    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        collection_id = (
            await session.execute(
                text(
                    "INSERT INTO collection (namespace_id, external_key) "
                    "VALUES (:ns, 'c') RETURNING id"
                ),
                {"ns": ns},
            )
        ).scalar_one()
        document_id = (
            await session.execute(
                text(
                    "INSERT INTO document (namespace_id, collection_id, external_key) "
                    "VALUES (:ns, :c, 'd') RETURNING id"
                ),
                {"ns": ns, "c": collection_id},
            )
        ).scalar_one()
    yield document_id
    # Leave no fetch rows behind: a later downgrade test refuses to run over them.
    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        await session.execute(text("DELETE FROM collection WHERE id = :c"), {"c": collection_id})


async def _insert(
    app_db: Database,
    ns: uuid.UUID,
    document_id: uuid.UUID,
    *,
    origin: str,
    status: str | None,
    source_url: str | None = None,
    stored: bool | None = None,
    superseded: bool = False,
) -> None:
    """Insert one row; ``stored`` defaults to ``status == 'stored'`` (hash, size, mime set)."""
    columns = _STORED if (stored if stored is not None else status == "stored") else _UNSET
    status_sql = "NULL" if status is None else ":st"
    async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
        await session.execute(
            text(
                "INSERT INTO document_file (namespace_id, document_id, origin, storage_key, "  # noqa: S608
                "mime_type, size_bytes, content_hash, status, source_url, superseded_at) "
                f"VALUES (:ns, :d, :o, :sk, {columns['mime']}, {columns['size']}, "
                f"{columns['hash']}, {status_sql}, :url, CASE WHEN :sup THEN now() END)"
            ),
            {
                "ns": ns,
                "d": document_id,
                "o": origin,
                "sk": f"k/{uuid.uuid4()}",
                "st": status,
                "url": source_url,
                "sup": superseded,
            },
        )


@pytest.mark.parametrize("status", ["pending", "stored", "failed"])
async def test_fetch_row_accepts_every_lifecycle_status(
    app_db: Database, world: dict[str, uuid.UUID], document: uuid.UUID, status: str
) -> None:
    await _insert(
        app_db, world["ns_a"], document, origin="fetch", status=status, source_url=_FETCH_URL
    )


async def test_fetch_row_requires_source_url(
    app_db: Database, world: dict[str, uuid.UUID], document: uuid.UUID
) -> None:
    with pytest.raises(IntegrityError, match="ck_document_file_fetch_has_source_url"):
        await _insert(app_db, world["ns_a"], document, origin="fetch", status="pending")


@pytest.mark.parametrize("origin", ["inline", "upload"])
async def test_non_fetch_row_rejects_source_url(
    app_db: Database, world: dict[str, uuid.UUID], document: uuid.UUID, origin: str
) -> None:
    with pytest.raises(IntegrityError, match="ck_document_file_fetch_has_source_url"):
        await _insert(
            app_db, world["ns_a"], document, origin=origin, status="stored", source_url=_FETCH_URL
        )


@pytest.mark.parametrize("origin", ["inline", "upload"])
@pytest.mark.parametrize("status", ["pending", "failed"])
async def test_inline_or_upload_row_must_be_stored(
    app_db: Database, world: dict[str, uuid.UUID], document: uuid.UUID, origin: str, status: str
) -> None:
    with pytest.raises(IntegrityError, match="ck_document_file_non_fetch_is_stored"):
        await _insert(app_db, world["ns_a"], document, origin=origin, status=status)


async def test_stored_row_requires_hash_size_and_mime(
    app_db: Database, world: dict[str, uuid.UUID], document: uuid.UUID
) -> None:
    with pytest.raises(IntegrityError, match="ck_document_file_stored_iff_content_known"):
        await _insert(
            app_db,
            world["ns_a"],
            document,
            origin="fetch",
            status="stored",
            source_url=_FETCH_URL,
            stored=False,
        )


@pytest.mark.parametrize("status", ["pending", "failed"])
async def test_pending_or_failed_row_rejects_hash_size_and_mime(
    app_db: Database, world: dict[str, uuid.UUID], document: uuid.UUID, status: str
) -> None:
    with pytest.raises(IntegrityError, match="ck_document_file_stored_iff_content_known"):
        await _insert(
            app_db,
            world["ns_a"],
            document,
            origin="fetch",
            status=status,
            source_url=_FETCH_URL,
            stored=True,
        )


@pytest.mark.parametrize("origin", ["inline", "upload"])
async def test_failed_status_allowed_only_for_fetch(
    app_db: Database, world: dict[str, uuid.UUID], document: uuid.UUID, origin: str
) -> None:
    with pytest.raises(IntegrityError, match="ck_document_file_non_fetch_is_stored"):
        await _insert(app_db, world["ns_a"], document, origin=origin, status="failed")


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/a",
        "ftp://example.com/a",
        "example.com/a",
        "",
        "https://" + "a" * 2041,  # 2049 characters
    ],
)
async def test_source_url_must_be_https_and_bounded(
    app_db: Database, world: dict[str, uuid.UUID], document: uuid.UUID, url: str
) -> None:
    with pytest.raises(IntegrityError, match="ck_document_file_source_url_https_bounded"):
        await _insert(
            app_db, world["ns_a"], document, origin="fetch", status="pending", source_url=url
        )


async def test_source_url_at_the_length_limit_is_accepted(
    app_db: Database, world: dict[str, uuid.UUID], document: uuid.UUID
) -> None:
    await _insert(
        app_db,
        world["ns_a"],
        document,
        origin="fetch",
        status="pending",
        source_url="https://" + "a" * 2040,  # 2048 characters
    )


async def test_unknown_status_is_rejected(
    app_db: Database, world: dict[str, uuid.UUID], document: uuid.UUID
) -> None:
    with pytest.raises(IntegrityError, match="ck_document_file_status_valid"):
        await _insert(
            app_db, world["ns_a"], document, origin="fetch", status="done", source_url=_FETCH_URL
        )


async def test_pending_fetch_row_counts_as_the_current_source(
    app_db: Database, world: dict[str, uuid.UUID], document: uuid.UUID
) -> None:
    ns = world["ns_a"]
    await _insert(app_db, ns, document, origin="fetch", status="pending", source_url=_FETCH_URL)

    with pytest.raises(IntegrityError, match="uq_document_file_namespace_id_document_id_current"):
        await _insert(app_db, ns, document, origin="upload", status="stored")


async def test_status_has_no_default(
    app_db: Database, world: dict[str, uuid.UUID], document: uuid.UUID, migrated_db: DbUrls
) -> None:
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        default = (
            await conn.execute(
                text(
                    "SELECT column_default FROM information_schema.columns "
                    "WHERE table_name = 'document_file' AND column_name = 'status'"
                )
            )
        ).scalar_one()
    assert default is None
    with pytest.raises(IntegrityError, match="status"):
        await _insert(app_db, world["ns_a"], document, origin="upload", status=None)


@pytest.mark.parametrize("column", ["content_hash", "size_bytes", "mime_type"])
async def test_content_columns_are_nullable(migrated_db: DbUrls, column: str) -> None:
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        nullable = (
            await conn.execute(
                text(
                    "SELECT is_nullable FROM information_schema.columns "
                    "WHERE table_name = 'document_file' AND column_name = :c"
                ),
                {"c": column},
            )
        ).scalar_one()
    assert nullable == "YES"


async def test_cross_namespace_fetch_row_is_invisible(
    app_db: Database, world: dict[str, uuid.UUID], document: uuid.UUID
) -> None:
    await _insert(
        app_db, world["ns_a"], document, origin="fetch", status="pending", source_url=_FETCH_URL
    )

    async with app_db.unit_of_work(RlsContext(namespace_id=world["ns_b"])) as session:
        seen = (await session.execute(text("SELECT count(*) FROM document_file"))).scalar_one()
        updated = (
            await session.execute(text("UPDATE document_file SET source_url = 'https://x.io/'"))
        ).rowcount  # type: ignore[attr-defined]  # reason: CursorResult
    assert (seen, updated) == (0, 0)


async def test_existing_stored_rows_survive_upgrade(
    app_db: Database, world: dict[str, uuid.UUID], migrated_db: DbUrls
) -> None:
    ns = world["ns_a"]
    await asyncio.to_thread(_downgrade_to, migrated_db.owner, "0005")
    try:
        async with owner_engine(migrated_db) as eng, eng.begin() as conn:
            await conn.execute(
                text("SELECT set_config('app.namespace_id', :ns, true)"), {"ns": str(ns)}
            )
            collection_id = (
                await conn.execute(
                    text(
                        "INSERT INTO collection (namespace_id, external_key) "
                        "VALUES (:ns, 'old') RETURNING id"
                    ),
                    {"ns": ns},
                )
            ).scalar_one()
            document_id = (
                await conn.execute(
                    text(
                        "INSERT INTO document (namespace_id, collection_id, external_key) "
                        "VALUES (:ns, :c, 'old') RETURNING id"
                    ),
                    {"ns": ns, "c": collection_id},
                )
            ).scalar_one()
            await conn.execute(
                text(
                    "INSERT INTO document_file (namespace_id, document_id, origin, storage_key, "
                    "mime_type, size_bytes, content_hash, status) "
                    "VALUES (:ns, :d, 'upload', 'old/key', 'text/plain', 5, 'abc', 'stored')"
                ),
                {"ns": ns, "d": document_id},
            )
        await asyncio.to_thread(upgrade_head, migrated_db.owner)

        async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
            row = (
                await session.execute(
                    text(
                        "SELECT status, content_hash, size_bytes, mime_type, source_url "
                        "FROM document_file WHERE document_id = :d"
                    ),
                    {"d": document_id},
                )
            ).one()
    finally:
        await asyncio.to_thread(upgrade_head, migrated_db.owner)
        async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
            await session.execute(text("DELETE FROM collection WHERE external_key = 'old'"))
    assert tuple(row) == ("stored", "abc", 5, "text/plain", None)


async def test_downgrade_fails_loudly_when_fetch_rows_exist(
    app_db: Database, world: dict[str, uuid.UUID], document: uuid.UUID, migrated_db: DbUrls
) -> None:
    await _insert(
        app_db, world["ns_a"], document, origin="fetch", status="pending", source_url=_FETCH_URL
    )

    with pytest.raises(DBAPIError, match=_DOWNGRADE_ERROR):
        await asyncio.to_thread(_downgrade_to, migrated_db.owner, "0005")

    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        version = (await conn.execute(text("SELECT version_num FROM alembic_version"))).scalar_one()
        forced = (
            await conn.execute(
                text("SELECT relforcerowsecurity FROM pg_class WHERE relname = 'document_file'")
            )
        ).scalar_one()
    assert version == alembic_head()  # the failed run rolled back, head's downgrade included
    assert forced is True


async def test_downgrade_to_0005_then_upgrade_restores_the_fetch_schema(
    migrated_db: DbUrls,
) -> None:
    await asyncio.to_thread(_downgrade_to, migrated_db.owner, "0005")
    try:
        async with owner_engine(migrated_db) as eng, eng.connect() as conn:
            columns = (
                await conn.execute(
                    text(
                        "SELECT column_name, is_nullable, column_default "
                        "FROM information_schema.columns WHERE table_name = 'document_file' "
                        "AND column_name IN ('source_url', 'content_hash', 'status')"
                    )
                )
            ).all()
        old = {c.column_name: (c.is_nullable, c.column_default) for c in columns}
    finally:
        await asyncio.to_thread(upgrade_head, migrated_db.owner)

    assert "source_url" not in old
    assert old["content_hash"][0] == "NO"
    assert "pending" in old["status"][1]
