"""Database errors must not echo bound parameters (chunk text, vectors) in their messages."""

import uuid

import pytest
from sqlalchemy.exc import IntegrityError

from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.documents.repo import ChunkRepo
from qumind.core.documents.schemas import NewChunk
from tests.integration.conftest import DbUrls
from tests.integration.seeding import owner_engine, seed_client_app, seed_namespace

pytestmark = pytest.mark.integration

MARKER = "SECRET-CHUNK-TEXT-MARKER"


async def test_constraint_violation_message_does_not_contain_bound_chunk_text(
    app_db: Database, migrated_db: DbUrls
) -> None:
    async with owner_engine(migrated_db) as eng:
        ns = await seed_namespace(eng, await seed_client_app(eng, "a"), "a")
    chunk = NewChunk(
        ordinal=0,
        text=MARKER,
        token_count=3,
        heading_trail=(),
        document_path=(),
        page_start=None,
        page_end=None,
        embedding=(0.5,) * 1024,
    )

    with pytest.raises(IntegrityError) as raised:  # the document does not exist: FK violation
        async with app_db.unit_of_work(RlsContext(namespace_id=ns)) as session:
            await ChunkRepo().insert_version(
                session,
                ns,
                collection_id=uuid.uuid4(),
                document_id=uuid.uuid4(),
                content_hash="h",
                embedding_model="m",
                chunks=[chunk],
            )

    assert MARKER not in str(raised.value)
    assert "0.5, 0.5" not in str(raised.value)
