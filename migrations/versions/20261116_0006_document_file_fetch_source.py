"""document_file: fetch sources (pending and failed rows carry a URL, not content)

Revision ID: 0006
Revises: 0005
Create Date: 2026-11-16

Spec D29 (§6.3), plan P1-30b. Additive ``ALTER`` of ``document_file``, a new revision rather
than an edit of 0004 (0004 and 0005 may already be applied on developer databases).

* ``source_url text NULL``: the HTTPS URL of a fetch source. Never returned to clients.
* ``content_hash``, ``size_bytes``, and ``mime_type`` become nullable: a pending or failed
  fetch row has no received content yet.
* The status CHECK widens to ``pending | stored | failed`` and the status default is dropped,
  so every insert states the status (a forgotten status can no longer read as ``pending``).
* New CHECKs: a fetch row has a URL and no other row has one; only fetch rows may be
  ``pending`` or ``failed`` (inline and upload sources are written ``stored``); a row is
  ``stored`` exactly when hash, size, and media type are all set (and ``NULL`` otherwise); a
  URL is ``https://`` and at most 2048 characters. The existing ``*_non_empty`` and
  ``size_bytes_non_negative`` CHECKs pass on ``NULL`` and are kept.
* ``storage_key`` stays ``NOT NULL`` (pre-assigned from the row's id). The unique
  ``(namespace_id, storage_key)``, the one-current-source partial index (D26), RLS, and
  grants are unchanged: a pending or failed fetch row is the current source.

``downgrade()`` is for empty databases. It raises if any fetch row exists (it lifts FORCE
RLS for that check only, inside the migration transaction, because the owner would
otherwise see no rows), then restores the previous schema.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_NEW_CHECKS = (
    "ck_document_file_fetch_has_source_url",
    "ck_document_file_non_fetch_is_stored",
    "ck_document_file_stored_iff_content_known",
    "ck_document_file_source_url_https_bounded",
)


def upgrade() -> None:
    op.execute("ALTER TABLE document_file ADD COLUMN IF NOT EXISTS source_url text")
    op.execute("ALTER TABLE document_file ALTER COLUMN content_hash DROP NOT NULL")
    op.execute("ALTER TABLE document_file ALTER COLUMN size_bytes DROP NOT NULL")
    op.execute("ALTER TABLE document_file ALTER COLUMN mime_type DROP NOT NULL")
    op.execute("ALTER TABLE document_file ALTER COLUMN status DROP DEFAULT")

    op.execute("ALTER TABLE document_file DROP CONSTRAINT IF EXISTS ck_document_file_status_valid")
    op.execute(
        "ALTER TABLE document_file ADD CONSTRAINT ck_document_file_status_valid "
        "CHECK (status IN ('pending', 'stored', 'failed'))"
    )
    for name in _NEW_CHECKS:
        op.execute(f"ALTER TABLE document_file DROP CONSTRAINT IF EXISTS {name}")
    op.execute(
        "ALTER TABLE document_file ADD CONSTRAINT ck_document_file_fetch_has_source_url "
        "CHECK ((origin = 'fetch') = (source_url IS NOT NULL))"
    )
    op.execute(
        "ALTER TABLE document_file ADD CONSTRAINT ck_document_file_non_fetch_is_stored "
        "CHECK (origin = 'fetch' OR status = 'stored')"
    )
    op.execute(
        "ALTER TABLE document_file ADD CONSTRAINT ck_document_file_stored_iff_content_known "
        "CHECK (CASE WHEN status = 'stored' "
        "THEN content_hash IS NOT NULL AND size_bytes IS NOT NULL AND mime_type IS NOT NULL "
        "ELSE content_hash IS NULL AND size_bytes IS NULL AND mime_type IS NULL END)"
    )
    op.execute(
        "ALTER TABLE document_file ADD CONSTRAINT ck_document_file_source_url_https_bounded "
        "CHECK (source_url IS NULL "
        "OR (source_url LIKE 'https://%' AND char_length(source_url) <= 2048))"
    )


def downgrade() -> None:
    # The owner is bound by FORCE RLS and sees no rows without a namespace context, so lift
    # it for the check. The window is safe: it runs inside Alembic's single migration
    # transaction (transactional DDL), ALTER TABLE holds ACCESS EXCLUSIVE so no other
    # session sees the table unforced, it only affects the owner/migration role (qumind_app
    # stays bound), and FORCE is restored before any later step and rolled back on failure.
    op.execute("ALTER TABLE document_file NO FORCE ROW LEVEL SECURITY")
    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM document_file WHERE origin = 'fetch') THEN
                RAISE EXCEPTION
                    'cannot downgrade 0006: document_file still has fetch rows (delete them first)';
            END IF;
        END
        $$
        """
    )
    op.execute("ALTER TABLE document_file FORCE ROW LEVEL SECURITY")

    for name in _NEW_CHECKS:
        op.execute(f"ALTER TABLE document_file DROP CONSTRAINT IF EXISTS {name}")
    op.execute("ALTER TABLE document_file DROP CONSTRAINT IF EXISTS ck_document_file_status_valid")
    op.execute(
        "ALTER TABLE document_file ADD CONSTRAINT ck_document_file_status_valid "
        "CHECK (status IN ('pending', 'stored'))"
    )
    op.execute("ALTER TABLE document_file ALTER COLUMN status SET DEFAULT 'pending'")
    op.execute("ALTER TABLE document_file DROP COLUMN IF EXISTS source_url")
    op.execute("ALTER TABLE document_file ALTER COLUMN mime_type SET NOT NULL")
    op.execute("ALTER TABLE document_file ALTER COLUMN size_bytes SET NOT NULL")
    op.execute("ALTER TABLE document_file ALTER COLUMN content_hash SET NOT NULL")
