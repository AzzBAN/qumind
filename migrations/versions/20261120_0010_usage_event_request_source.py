"""usage_event: request source for synchronous model calls

Revision ID: 0010
Revises: 0009
Create Date: 2026-11-20

Spec §6.3, D20, D36, plan P2B-07. Additive ``ALTER`` of ``usage_event``.

* ``request_id uuid NULL``: per-call correlation id for synchronous model calls (e.g.
  similarity scoring). No foreign key (ledger semantics; there is no request table).
* ``ck_usage_event_source_valid`` widens to ``job | indexing | request``.
* ``ck_usage_event_source_columns_match`` enforces three mutually exclusive column shapes:
  - ``job``: ``job_id``, ``job_attempt`` set; document columns and ``request_id`` NULL.
  - ``indexing``: ``document_id``, ``document_key``, ``collection_key`` set; job columns
    and ``request_id`` NULL.
  - ``request``: ``request_id`` set; job and document columns NULL.
* ``ix_usage_event_namespace_id_request_id`` indexes ``(namespace_id, request_id)``,
  matching ``ix_usage_event_namespace_id_job_id`` and
  ``ix_usage_event_namespace_id_document_id``.
* Existing RLS (``ENABLE`` + ``FORCE`` + ``usage_event_isolation``), composite FK
  ``(namespace_id, job_id)`` (MATCH SIMPLE skips NULL ``job_id``), and ``qumind_app``
  grants (``SELECT, INSERT``) remain unchanged.

``downgrade()`` raises if any ``source = 'request'`` (or non-null ``request_id``) row
exists (lifting FORCE RLS only for that check inside Alembic's migration transaction,
following migration 0006), then restores the 0003 constraints and drops the index and
column.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0010"
down_revision: str | None = "0009"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("ALTER TABLE usage_event ADD COLUMN IF NOT EXISTS request_id uuid")

    op.execute("ALTER TABLE usage_event DROP CONSTRAINT IF EXISTS ck_usage_event_source_valid")
    op.execute(
        "ALTER TABLE usage_event ADD CONSTRAINT ck_usage_event_source_valid "
        "CHECK (source IN ('job', 'indexing', 'request'))"
    )

    op.execute(
        "ALTER TABLE usage_event DROP CONSTRAINT IF EXISTS ck_usage_event_source_columns_match"
    )
    op.execute(
        """
        ALTER TABLE usage_event ADD CONSTRAINT ck_usage_event_source_columns_match CHECK (
            (source = 'job' AND job_id IS NOT NULL AND job_attempt IS NOT NULL
                AND document_id IS NULL AND document_key IS NULL
                AND collection_key IS NULL AND request_id IS NULL)
            OR (source = 'indexing' AND document_id IS NOT NULL
                AND document_key IS NOT NULL AND collection_key IS NOT NULL
                AND job_id IS NULL AND job_attempt IS NULL AND request_id IS NULL)
            OR (source = 'request' AND request_id IS NOT NULL
                AND job_id IS NULL AND job_attempt IS NULL
                AND document_id IS NULL AND document_key IS NULL
                AND collection_key IS NULL)
        )
        """
    )

    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_usage_event_namespace_id_request_id "
        "ON usage_event (namespace_id, request_id)"
    )


def downgrade() -> None:
    # The owner is bound by FORCE RLS and sees no rows without a namespace context, so lift
    # it for the check. The window is safe: it runs inside Alembic's single migration
    # transaction (transactional DDL), ALTER TABLE holds ACCESS EXCLUSIVE so no other
    # session sees the table unforced, it only affects the owner/migration role (qumind_app
    # stays bound), and FORCE is restored before any later step and rolled back on failure.
    op.execute("ALTER TABLE usage_event NO FORCE ROW LEVEL SECURITY")
    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (
                SELECT 1 FROM usage_event WHERE source = 'request' OR request_id IS NOT NULL
            ) THEN
                RAISE EXCEPTION
                    'cannot downgrade 0010: usage_event still has request rows (delete them first)';
            END IF;
        END
        $$
        """
    )
    op.execute("ALTER TABLE usage_event FORCE ROW LEVEL SECURITY")

    op.execute("DROP INDEX IF EXISTS ix_usage_event_namespace_id_request_id")
    op.execute(
        "ALTER TABLE usage_event DROP CONSTRAINT IF EXISTS ck_usage_event_source_columns_match"
    )
    op.execute(
        """
        ALTER TABLE usage_event ADD CONSTRAINT ck_usage_event_source_columns_match CHECK (
            (source = 'job' AND job_id IS NOT NULL AND job_attempt IS NOT NULL
                AND document_id IS NULL AND document_key IS NULL
                AND collection_key IS NULL)
            OR (source = 'indexing' AND document_id IS NOT NULL
                AND document_key IS NOT NULL AND collection_key IS NOT NULL
                AND job_id IS NULL AND job_attempt IS NULL)
        )
        """
    )
    op.execute("ALTER TABLE usage_event DROP CONSTRAINT IF EXISTS ck_usage_event_source_valid")
    op.execute(
        "ALTER TABLE usage_event ADD CONSTRAINT ck_usage_event_source_valid "
        "CHECK (source IN ('job', 'indexing'))"
    )
    op.execute("ALTER TABLE usage_event DROP COLUMN IF EXISTS request_id")
