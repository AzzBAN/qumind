"""Permanent RLS audit read from the catalog (spec D24; isolation rules).

Run as the owner so the catalog is read exactly as migrations left it. A new namespaced table
without row-level security, or a permissive policy that opens rows to the runtime role, fails.
"""

import re
from dataclasses import dataclass

import pytest
from sqlalchemy import text

from tests.integration.seeding import owner_engine
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration

APP_ROLE = "qumind_app"
SWEEPER_ROLE = "qumind_sweeper"
SELECT_CMD = "r"
# Tables on which the sweeper role (and only it) may read every row; ``namespace`` has no
# ``namespace_id`` column, so it is audited here but not in the namespaced-table loop.
SWEEPER_TABLES = frozenset(
    {"document", "document_file", "job", "storage_deletion", "webhook_delivery", "namespace"}
)
NAMESPACE_SCOPE = re.compile(
    r"NULLIF\(current_setting\('app\.namespace_id'(::text)?, true\), ''(::text)?\)"
)

_TABLES_SQL = text(
    """
    SELECT c.relname AS name, c.relrowsecurity AS rls, c.relforcerowsecurity AS forced
    FROM pg_class c
    JOIN pg_namespace n ON n.oid = c.relnamespace
    WHERE n.nspname = 'public' AND c.relkind IN ('r', 'p')
      AND EXISTS (
        SELECT 1 FROM pg_attribute a
        WHERE a.attrelid = c.oid AND a.attname = 'namespace_id' AND NOT a.attisdropped
      )
    ORDER BY c.relname
    """
)
_POLICIES_SQL = text(
    """
    SELECT c.relname AS tbl, p.polname AS name, p.polcmd AS cmd, p.polpermissive AS permissive,
      COALESCE(pg_get_expr(p.polqual, p.polrelid), '') AS qual,
      COALESCE(pg_get_expr(p.polwithcheck, p.polrelid), '') AS check_expr,
      COALESCE(
        (SELECT array_agg(CASE WHEN r = 0 THEN 'PUBLIC' ELSE (SELECT rolname FROM pg_roles
          WHERE oid = r) END ORDER BY r) FROM unnest(p.polroles) AS r), ARRAY[]::text[]
      ) AS roles,
      EXISTS (
        SELECT 1 FROM unnest(p.polroles) AS r
        WHERE r = 0 OR pg_has_role(:app, r, 'USAGE')
      ) AS applies_to_app
    FROM pg_policy p
    JOIN pg_class c ON c.oid = p.polrelid
    JOIN pg_namespace n ON n.oid = c.relnamespace
    WHERE n.nspname = 'public'
    ORDER BY c.relname, p.polname
    """
)


@dataclass(frozen=True, slots=True)
class Table:
    name: str
    has_rls: bool
    is_forced: bool


@dataclass(frozen=True, slots=True)
class Policy:
    table: str
    name: str
    command: str
    is_permissive: bool
    using: str
    check: str
    roles: tuple[str, ...]
    applies_to_app: bool

    @property
    def is_unconditional(self) -> bool:
        return self.is_permissive and self.using.strip().lower() == "true"


def _decode(command: bytes | str) -> str:
    return command.decode() if isinstance(command, bytes) else command


async def _catalog(urls: DbUrls) -> tuple[list[Table], list[Policy]]:
    async with owner_engine(urls) as eng, eng.connect() as conn:
        tables = [Table(r.name, r.rls, r.forced) for r in (await conn.execute(_TABLES_SQL)).all()]
        policies = [
            Policy(
                r.tbl,
                r.name,
                _decode(r.cmd),
                r.permissive,
                r.qual,
                r.check_expr,
                tuple(r.roles),
                r.applies_to_app,
            )
            for r in (await conn.execute(_POLICIES_SQL, {"app": APP_ROLE})).all()
        ]
    return tables, policies


async def test_every_namespaced_table_has_forced_rls_scoped_to_the_namespace_setting(
    migrated_db: DbUrls,
) -> None:
    tables, policies = await _catalog(migrated_db)

    assert tables, "no table with a namespace_id column was found"
    for table in tables:
        scoped = [
            p
            for p in policies
            if p.table == table.name
            and p.is_permissive
            and NAMESPACE_SCOPE.search(p.using)
            and NAMESPACE_SCOPE.search(p.check)
            and p.applies_to_app
        ]
        assert table.has_rls, f"{table.name}: row level security is off"
        assert table.is_forced, f"{table.name}: row level security is not forced"
        assert scoped, f"{table.name}: no policy scopes the runtime role by app.namespace_id"


async def test_no_permissive_true_policy_applies_to_the_runtime_role_or_public(
    migrated_db: DbUrls,
) -> None:
    _, policies = await _catalog(migrated_db)

    open_to_app = [
        f"{p.table}.{p.name}" for p in policies if p.is_unconditional and p.applies_to_app
    ]

    assert open_to_app == []


async def test_unconditional_policies_exist_only_for_the_sweeper_and_are_select_only(
    migrated_db: DbUrls,
) -> None:
    _, policies = await _catalog(migrated_db)

    unconditional = [p for p in policies if p.is_unconditional]

    assert {p.table for p in unconditional} == SWEEPER_TABLES
    for policy in unconditional:
        assert policy.roles == (SWEEPER_ROLE,), (
            f"{policy.table}.{policy.name}: roles {policy.roles}"
        )
        assert policy.command == SELECT_CMD, f"{policy.table}.{policy.name}: not FOR SELECT"
        assert not policy.applies_to_app
        assert "PUBLIC" not in policy.roles
