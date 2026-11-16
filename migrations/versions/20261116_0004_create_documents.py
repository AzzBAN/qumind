"""create collection, document, document_file, storage_deletion

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-16

Spec §6.3 (A3, D16, D18, D21), plan P1-20.

* All four tables are namespaced: ``namespace_id NOT NULL`` (FK ``ON DELETE RESTRICT``,
  per the purge convention), RLS ENABLE + FORCE, and a policy on
  ``NULLIF(current_setting('app.namespace_id', true), '')::uuid`` (fails closed when unset).
* Parent links are composite ``(namespace_id, parent_id)`` foreign keys, so a child row
  can never point at a parent in another namespace. They are ``ON DELETE CASCADE``: deleting
  a collection or document hard-deletes its children (spec §6.3). The matching
  ``UNIQUE (namespace_id, id)`` on the parents backs them.
* ``document.content_hash`` is the latest content received; ``indexed_content_hash`` is the
  version retrieval serves (NULL until first indexed). ``index_error`` is client-safe JSON.
* ``document_file`` rows are kept when replaced as a content source (D21), so there is no
  plain uniqueness on ``document_id``. Instead ``superseded_at`` marks the current source
  (``NULL`` = current, D26) and a partial unique index allows at most one current row per
  document. ``origin`` (``inline``, ``upload``, ``fetch``) records how the source arrived;
  inline content is stored as a file object like any other (D25).
* ``storage_deletion`` is the stored-file delete outbox (D18): one row per deleted document
  or collection prefix. The runtime role may DELETE its rows (the worker removes a row
  after the files are gone). The narrow SECURITY DEFINER sweeper function arrives with the
  worker task, not here.
* Every table has ``created_at`` and ``updated_at``; ``updated_at`` is maintained by the ORM
  (``onupdate``), as in earlier migrations (no trigger).
* The runtime role gets SELECT, INSERT, UPDATE, DELETE on all four (hard deletes are an
  application operation; usage rows, which are append-only, live in 0003).
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_NAMESPACE_MATCH = "namespace_id = NULLIF(current_setting('app.namespace_id', true), '')::uuid"
_TABLES = ("collection", "document", "document_file", "storage_deletion")


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS collection (
            id uuid NOT NULL DEFAULT gen_random_uuid(),
            namespace_id uuid NOT NULL,
            external_key text NOT NULL,
            title text,
            metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT pk_collection PRIMARY KEY (id),
            CONSTRAINT fk_collection_namespace_id_namespace
                FOREIGN KEY (namespace_id) REFERENCES namespace (id) ON DELETE RESTRICT,
            CONSTRAINT uq_collection_namespace_id_external_key
                UNIQUE (namespace_id, external_key),
            CONSTRAINT uq_collection_namespace_id_id UNIQUE (namespace_id, id),
            CONSTRAINT ck_collection_external_key_non_empty CHECK (external_key <> '')
        )
        """
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS document (
            id uuid NOT NULL DEFAULT gen_random_uuid(),
            namespace_id uuid NOT NULL,
            collection_id uuid NOT NULL,
            external_key text NOT NULL,
            path jsonb NOT NULL DEFAULT '[]'::jsonb,
            title text,
            content_hash text,
            indexed_content_hash text,
            source_updated_at timestamptz,
            status text NOT NULL DEFAULT 'pending',
            index_error jsonb,
            metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT pk_document PRIMARY KEY (id),
            CONSTRAINT fk_document_namespace_id_namespace
                FOREIGN KEY (namespace_id) REFERENCES namespace (id) ON DELETE RESTRICT,
            CONSTRAINT fk_document_namespace_id_collection
                FOREIGN KEY (namespace_id, collection_id)
                REFERENCES collection (namespace_id, id) ON DELETE CASCADE,
            CONSTRAINT uq_document_namespace_id_collection_id_external_key
                UNIQUE (namespace_id, collection_id, external_key),
            CONSTRAINT uq_document_namespace_id_id UNIQUE (namespace_id, id),
            CONSTRAINT uq_document_namespace_id_collection_id_id
                UNIQUE (namespace_id, collection_id, id),
            CONSTRAINT ck_document_external_key_non_empty CHECK (external_key <> ''),
            CONSTRAINT ck_document_status_valid
                CHECK (status IN ('pending', 'indexed', 'failed')),
            CONSTRAINT ck_document_path_is_array CHECK (jsonb_typeof(path) = 'array')
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_document_namespace_id_collection_id "
        "ON document (namespace_id, collection_id)"
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS document_file (
            id uuid NOT NULL DEFAULT gen_random_uuid(),
            namespace_id uuid NOT NULL,
            document_id uuid NOT NULL,
            origin text NOT NULL,
            storage_key text NOT NULL,
            mime_type text NOT NULL,
            size_bytes bigint NOT NULL,
            content_hash text NOT NULL,
            status text NOT NULL DEFAULT 'pending',
            superseded_at timestamptz,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT pk_document_file PRIMARY KEY (id),
            CONSTRAINT fk_document_file_namespace_id_namespace
                FOREIGN KEY (namespace_id) REFERENCES namespace (id) ON DELETE RESTRICT,
            CONSTRAINT fk_document_file_namespace_id_document
                FOREIGN KEY (namespace_id, document_id)
                REFERENCES document (namespace_id, id) ON DELETE CASCADE,
            CONSTRAINT uq_document_file_namespace_id_storage_key
                UNIQUE (namespace_id, storage_key),
            CONSTRAINT ck_document_file_origin_valid
                CHECK (origin IN ('inline', 'upload', 'fetch')),
            CONSTRAINT ck_document_file_status_valid CHECK (status IN ('pending', 'stored')),
            CONSTRAINT ck_document_file_size_bytes_non_negative CHECK (size_bytes >= 0),
            CONSTRAINT ck_document_file_storage_key_non_empty CHECK (storage_key <> ''),
            CONSTRAINT ck_document_file_mime_type_non_empty CHECK (mime_type <> ''),
            CONSTRAINT ck_document_file_content_hash_non_empty CHECK (content_hash <> '')
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_document_file_namespace_id_document_id "
        "ON document_file (namespace_id, document_id)"
    )
    op.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_document_file_namespace_id_document_id_current "
        "ON document_file (namespace_id, document_id) WHERE superseded_at IS NULL"
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS storage_deletion (
            id uuid NOT NULL DEFAULT gen_random_uuid(),
            namespace_id uuid NOT NULL,
            storage_prefix text NOT NULL,
            attempts integer NOT NULL DEFAULT 0,
            next_attempt_at timestamptz NOT NULL DEFAULT now(),
            last_error text,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT pk_storage_deletion PRIMARY KEY (id),
            CONSTRAINT fk_storage_deletion_namespace_id_namespace
                FOREIGN KEY (namespace_id) REFERENCES namespace (id) ON DELETE RESTRICT,
            CONSTRAINT ck_storage_deletion_attempts_non_negative CHECK (attempts >= 0),
            CONSTRAINT ck_storage_deletion_storage_prefix_non_empty
                CHECK (storage_prefix <> '')
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_storage_deletion_namespace_id "
        "ON storage_deletion (namespace_id)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_storage_deletion_next_attempt_at "
        "ON storage_deletion (next_attempt_at)"
    )

    for table in _TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
        op.execute(f"DROP POLICY IF EXISTS {table}_isolation ON {table}")
        op.execute(
            f"CREATE POLICY {table}_isolation ON {table} "
            f"USING ({_NAMESPACE_MATCH}) WITH CHECK ({_NAMESPACE_MATCH})"
        )
        op.execute(f"GRANT SELECT, INSERT, UPDATE, DELETE ON {table} TO qumind_app")


def downgrade() -> None:
    # Dropping a table removes its policies, indexes, and grants. Children first.
    for table in ("storage_deletion", "document_file", "document", "collection"):
        op.execute(f"DROP TABLE IF EXISTS {table}")
