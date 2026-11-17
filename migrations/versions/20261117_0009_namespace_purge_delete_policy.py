"""namespace purge delete policy

Revision ID: 0009
Revises: 0008
Create Date: 2026-11-17

Spec §6.13, D15, D17, D24, plan P1-44.

``namespace`` has FORCE ROW LEVEL SECURITY with SELECT, INSERT and UPDATE policies only, so
the owner's ``DELETE FROM namespace`` removes 0 rows silently (no policy, no row). Purge, the
last step of a hard delete, needs a DELETE path. This adds a policy that applies to
``qumind_owner`` only and matches just the namespace named by ``app.namespace_id`` while its
status is ``purging``; an unset context fails closed (NULLIF).

``qumind_app`` keeps no DELETE grant and no DELETE policy on ``namespace``.

Audit of the other purge tables (``usage_event``, ``webhook_delivery``, ``job``,
``storage_deletion``, ``topic_chunk``, ``topic_alias``, ``topic``, ``chunk``,
``document_file``, ``document``, ``collection``): each owner-owned table already has a
``<table>_isolation`` policy with no ``FOR`` clause, i.e. ``FOR ALL``, so DELETE is covered
with the same fail-closed namespace predicate, and the owner holds every privilege on its own
tables. No change is needed for them.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0009"
down_revision: str | None = "0008"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("DROP POLICY IF EXISTS namespace_purge_delete ON namespace")
    op.execute(
        "CREATE POLICY namespace_purge_delete ON namespace FOR DELETE TO qumind_owner "
        "USING (id = NULLIF(current_setting('app.namespace_id', true), '')::uuid "
        "AND status = 'purging')"
    )


def downgrade() -> None:
    op.execute("DROP POLICY IF EXISTS namespace_purge_delete ON namespace")
