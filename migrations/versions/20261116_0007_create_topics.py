"""create topic, topic_alias, topic_chunk

Revision ID: 0007
Revises: 0006
Create Date: 2026-11-16

Spec §6.3, §6.5 (topic index, merge, aliases), plan P1-31 (renumbered from 0006 by P1-30b).

* All three tables are namespaced: ``namespace_id NOT NULL`` (FK ``ON DELETE RESTRICT``, per
  the purge convention), RLS ENABLE + FORCE, and a policy on
  ``NULLIF(current_setting('app.namespace_id', true), '')::uuid`` (fails closed when unset).
* Every parent link is a composite ``(namespace_id, ...)`` FK, so a row can never point into
  another namespace. They cascade: deleting a collection removes its topics, their aliases,
  and their links; deleting a chunk removes only its links (re-indexing deletes old chunks and
  their topic links together, B17).
* ``topic`` is a canonical, per-collection concept (D6). ``embedding`` is ``vector(1024)``
  (same dimension as ``chunk``, B3/O1), ``NOT NULL``: a topic is written only once embedded,
  because merging compares embeddings. ``embedding_model`` is ``NOT NULL``; similarity queries
  must filter on the active model. HNSW (``vector_cosine_ops``, pgvector defaults) serves
  topic merge and ``targeted`` retrieval; like ``chunk`` it is a global index, so filtered
  queries rely on pgvector >= 0.8 iterative scans (B19). ``document_count`` is the number of
  documents currently linking the topic (A12 hides topics at 0); the merge service maintains it.
* ``topic_alias`` maps a merged-away topic ID to its canonical topic. ``old_topic_id`` has no
  FK: the old ``topic`` row is deleted at merge time, and the alias is what keeps the ID
  resolvable. Chains are collapsed by the merge service (UPDATE ``canonical_topic_id``), so
  ``resolve_topic_ids`` stays a single lookup. An alias is removed with its canonical topic.
* ``topic_chunk`` links a topic to the chunks that cover it, with a ``weight`` (>= 0) used to
  pick the best chunks per topic. ``PRIMARY KEY (topic_id, chunk_id)``; the reverse index on
  ``(namespace_id, chunk_id)`` serves chunk-side cleanup and the cascade from ``chunk``.
* The runtime role gets SELECT, INSERT, UPDATE, DELETE on all three.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0007"
down_revision: str | None = "0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_NAMESPACE_MATCH = "namespace_id = NULLIF(current_setting('app.namespace_id', true), '')::uuid"
_TABLES = ("topic", "topic_alias", "topic_chunk")


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS topic (
            id uuid NOT NULL DEFAULT gen_random_uuid(),
            namespace_id uuid NOT NULL,
            collection_id uuid NOT NULL,
            label text NOT NULL,
            description text NOT NULL,
            embedding vector(1024) NOT NULL,
            embedding_model text NOT NULL,
            document_count integer NOT NULL DEFAULT 0,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT pk_topic PRIMARY KEY (id),
            CONSTRAINT fk_topic_namespace_id_namespace
                FOREIGN KEY (namespace_id) REFERENCES namespace (id) ON DELETE RESTRICT,
            CONSTRAINT fk_topic_namespace_id_collection
                FOREIGN KEY (namespace_id, collection_id)
                REFERENCES collection (namespace_id, id) ON DELETE CASCADE,
            CONSTRAINT uq_topic_namespace_id_id UNIQUE (namespace_id, id),
            CONSTRAINT ck_topic_label_non_empty CHECK (label <> ''),
            CONSTRAINT ck_topic_embedding_model_non_empty CHECK (embedding_model <> ''),
            CONSTRAINT ck_topic_document_count_non_negative CHECK (document_count >= 0)
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_topic_namespace_id_collection_id "
        "ON topic (namespace_id, collection_id)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_topic_embedding_hnsw "
        "ON topic USING hnsw (embedding vector_cosine_ops)"
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS topic_alias (
            old_topic_id uuid NOT NULL,
            namespace_id uuid NOT NULL,
            canonical_topic_id uuid NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT pk_topic_alias PRIMARY KEY (old_topic_id),
            CONSTRAINT fk_topic_alias_namespace_id_namespace
                FOREIGN KEY (namespace_id) REFERENCES namespace (id) ON DELETE RESTRICT,
            CONSTRAINT fk_topic_alias_namespace_id_topic
                FOREIGN KEY (namespace_id, canonical_topic_id)
                REFERENCES topic (namespace_id, id) ON DELETE CASCADE,
            CONSTRAINT ck_topic_alias_not_self CHECK (old_topic_id <> canonical_topic_id)
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_topic_alias_namespace_id_canonical_topic_id "
        "ON topic_alias (namespace_id, canonical_topic_id)"
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS topic_chunk (
            topic_id uuid NOT NULL,
            chunk_id uuid NOT NULL,
            namespace_id uuid NOT NULL,
            weight double precision NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT pk_topic_chunk PRIMARY KEY (topic_id, chunk_id),
            CONSTRAINT fk_topic_chunk_namespace_id_namespace
                FOREIGN KEY (namespace_id) REFERENCES namespace (id) ON DELETE RESTRICT,
            CONSTRAINT fk_topic_chunk_namespace_id_topic
                FOREIGN KEY (namespace_id, topic_id)
                REFERENCES topic (namespace_id, id) ON DELETE CASCADE,
            CONSTRAINT fk_topic_chunk_namespace_id_chunk
                FOREIGN KEY (namespace_id, chunk_id)
                REFERENCES chunk (namespace_id, id) ON DELETE CASCADE,
            CONSTRAINT ck_topic_chunk_weight_non_negative CHECK (weight >= 0)
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_topic_chunk_namespace_id_chunk_id "
        "ON topic_chunk (namespace_id, chunk_id)"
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
    # Dropping a table removes its policy, indexes, and grants. Children first.
    op.execute("DROP TABLE IF EXISTS topic_chunk")
    op.execute("DROP TABLE IF EXISTS topic_alias")
    op.execute("DROP TABLE IF EXISTS topic")
