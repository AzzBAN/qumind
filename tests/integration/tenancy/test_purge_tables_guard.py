"""Guards: PURGE_TABLES must track the schema (a new namespaced table cannot be forgotten)."""

import pytest
from sqlalchemy import text

from qumind.core.tenancy.purge import PURGE_TABLES
from tests.integration.seeding import owner_engine
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration


async def test_purge_tables_are_exactly_the_tables_with_a_namespace_id_column(
    migrated_db: DbUrls,
) -> None:
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        rows = await conn.execute(
            text(
                "SELECT c.table_name FROM information_schema.columns c "
                "JOIN information_schema.tables t USING (table_schema, table_name) "
                "WHERE c.table_schema = 'public' AND c.column_name = 'namespace_id' "
                "AND t.table_type = 'BASE TABLE'"
            )
        )
        found = {row.table_name for row in rows}

    assert found == set(PURGE_TABLES)
    assert len(PURGE_TABLES) == len(set(PURGE_TABLES))


async def test_purge_order_deletes_every_child_before_its_parent(migrated_db: DbUrls) -> None:
    async with owner_engine(migrated_db) as eng, eng.connect() as conn:
        rows = await conn.execute(
            text(
                "SELECT child.relname AS child, parent.relname AS parent "
                "FROM pg_constraint con "
                "JOIN pg_class child ON child.oid = con.conrelid "
                "JOIN pg_class parent ON parent.oid = con.confrelid "
                "WHERE con.contype = 'f' AND child.relnamespace = 'public'::regnamespace"
            )
        )
        edges = [(row.child, row.parent) for row in rows]

    within = [(c, p) for c, p in edges if c in PURGE_TABLES and p in PURGE_TABLES]
    assert within  # the schema has foreign keys between purge tables
    wrong = [(c, p) for c, p in within if PURGE_TABLES.index(c) > PURGE_TABLES.index(p)]
    assert wrong == []
