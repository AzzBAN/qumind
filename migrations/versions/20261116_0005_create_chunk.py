"""create chunk

Revision ID: 0005
Revises: 0004
Create Date: 2026-11-16

Spec §6.3 (A3, B3, B17, B19, O1), plan P1-25.

* ``chunk`` is namespaced: ``namespace_id NOT NULL`` (FK ``ON DELETE RESTRICT``, per the
  purge convention), RLS ENABLE + FORCE, and a policy on
  ``NULLIF(current_setting('app.namespace_id', true), '')::uuid`` (fails closed when unset).
* One composite FK ``(namespace_id, collection_id, document_id)`` references
  ``document (namespace_id, collection_id, id)`` (backed by 0004's
  ``UNIQUE (namespace_id, collection_id, id)``). A chunk can therefore never point at another
  namespace's document, nor carry a ``collection_id`` that differs from its document's, so the
  collection allow-list filter on ``chunk`` is trustworthy. It cascades: deleting a document
  hard-deletes its chunks, and deleting a collection does too via its documents (spec §6.3).
  ``collection_id`` is denormalized so vector search filters namespace and collection on the
  chunk row itself; documents never move between collections, so it cannot go stale.
* Versioning (B17). ``content_hash`` is the hash of the source version the chunk came from.
  Old and new chunk sets for one document coexist: ``UNIQUE (namespace_id, document_id,
  content_hash, ordinal)``. Retrieval serves only chunks whose ``content_hash`` equals
  ``document.indexed_content_hash``; indexing writes the new set, swaps the hash, then deletes
  the old set in one transaction. The unique key's prefix also serves "all chunks of a
  document version" lookups.
* ``embedding`` is ``vector(1024)`` (B3, O1: Qwen3-Embedding-0.6B), ``NOT NULL``: a chunk is
  written only once embedded. ``embedding_model`` is ``NOT NULL`` and every similarity query
  must filter on the active model. Changing the dimension means a new migration.
* HNSW (``vector_cosine_ops``) at pgvector defaults (m = 16, ef_construction = 64). It is a
  global index, so filtered queries rely on pgvector >= 0.8 iterative scans
  (``SET LOCAL hnsw.iterative_scan = relaxed_order``, B19) to return k rows when the
  namespace and allow-list filters are selective. Without it, HNSW filters after a fixed
  ``ef_search`` candidate list and can return fewer than k rows.
* ``page_start`` / ``page_end`` are nullable (PDF page range for citations; NULL for
  markdown and text). ``heading_trail`` and ``document_path`` are JSON arrays of strings.
* The runtime role gets SELECT, INSERT, UPDATE, DELETE.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_NAMESPACE_MATCH = "namespace_id = NULLIF(current_setting('app.namespace_id', true), '')::uuid"


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS chunk (
            id uuid NOT NULL DEFAULT gen_random_uuid(),
            namespace_id uuid NOT NULL,
            collection_id uuid NOT NULL,
            document_id uuid NOT NULL,
            content_hash text NOT NULL,
            ordinal integer NOT NULL,
            text text NOT NULL,
            token_count integer NOT NULL,
            heading_trail jsonb NOT NULL DEFAULT '[]'::jsonb,
            document_path jsonb NOT NULL DEFAULT '[]'::jsonb,
            page_start integer,
            page_end integer,
            embedding vector(1024) NOT NULL,
            embedding_model text NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT pk_chunk PRIMARY KEY (id),
            CONSTRAINT fk_chunk_namespace_id_namespace
                FOREIGN KEY (namespace_id) REFERENCES namespace (id) ON DELETE RESTRICT,
            CONSTRAINT fk_chunk_namespace_id_collection_id_document_id_document
                FOREIGN KEY (namespace_id, collection_id, document_id)
                REFERENCES document (namespace_id, collection_id, id) ON DELETE CASCADE,
            CONSTRAINT uq_chunk_namespace_id_document_id_content_hash_ordinal
                UNIQUE (namespace_id, document_id, content_hash, ordinal),
            CONSTRAINT uq_chunk_namespace_id_id UNIQUE (namespace_id, id),
            CONSTRAINT ck_chunk_content_hash_non_empty CHECK (content_hash <> ''),
            CONSTRAINT ck_chunk_embedding_model_non_empty CHECK (embedding_model <> ''),
            CONSTRAINT ck_chunk_ordinal_non_negative CHECK (ordinal >= 0),
            CONSTRAINT ck_chunk_token_count_non_negative CHECK (token_count >= 0),
            CONSTRAINT ck_chunk_heading_trail_is_array
                CHECK (jsonb_typeof(heading_trail) = 'array'),
            CONSTRAINT ck_chunk_document_path_is_array
                CHECK (jsonb_typeof(document_path) = 'array'),
            CONSTRAINT ck_chunk_page_range_valid
                CHECK (
                    (page_start IS NULL) = (page_end IS NULL)
                    AND (page_start IS NULL OR (page_start >= 1 AND page_end >= page_start))
                )
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_chunk_namespace_id_collection_id "
        "ON chunk (namespace_id, collection_id)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_chunk_embedding_hnsw "
        "ON chunk USING hnsw (embedding vector_cosine_ops)"
    )

    op.execute("ALTER TABLE chunk ENABLE ROW LEVEL SECURITY")
    op.execute("ALTER TABLE chunk FORCE ROW LEVEL SECURITY")
    op.execute("DROP POLICY IF EXISTS chunk_isolation ON chunk")
    op.execute(
        f"CREATE POLICY chunk_isolation ON chunk "
        f"USING ({_NAMESPACE_MATCH}) WITH CHECK ({_NAMESPACE_MATCH})"
    )
    op.execute("GRANT SELECT, INSERT, UPDATE, DELETE ON chunk TO qumind_app")


def downgrade() -> None:
    # Dropping the table removes its policy, indexes, and grants.
    op.execute("DROP TABLE IF EXISTS chunk")
