"""create usage_event ledger

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-15

Spec §6.3, plan D20, D22, P1-17.

* ``source`` ('job' | 'indexing') drives a CHECK on which id/key columns are set.
* ``document_id`` has NO foreign key (ledger: CASCADE would delete history, SET NULL would
  violate the CHECK, RESTRICT would block document deletes). ``document_key`` and
  ``collection_key`` are text snapshots (D22).
* ``job_id`` has no foreign key yet; migration 0008 adds ``job_id -> job.id``.
* ``namespace_id`` FK is ON DELETE RESTRICT. Purge (spec §6.13) deletes usage rows
  explicitly first, as the privileged role with ``app.namespace_id`` set (FORCE RLS applies
  to the owner too); the final namespace delete is then an invariant check that no ledger
  rows were missed.
* One row per model-call attempt (D12/O6): ``outcome`` is the gateway AttemptOutcome;
  ``has_server_usage`` is true when token counts were measured by the server. A non-measured
  ``estimated_input_tokens`` is kept separate from the measured ``input_tokens`` and is only
  allowed when ``has_server_usage`` is false.
* RLS ENABLE + FORCE. The runtime role gets SELECT and INSERT only: the ledger is
  append-only, so no UPDATE or DELETE (rows are removed only by purge as the owner role).
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_NAMESPACE_MATCH = "namespace_id = NULLIF(current_setting('app.namespace_id', true), '')::uuid"


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS usage_event (
            id uuid NOT NULL DEFAULT gen_random_uuid(),
            created_at timestamptz NOT NULL DEFAULT now(),
            namespace_id uuid NOT NULL,
            source text NOT NULL,
            job_id uuid,
            job_attempt integer,
            document_id uuid,
            document_key text,
            collection_key text,
            role text NOT NULL,
            model text NOT NULL,
            input_tokens integer NOT NULL,
            output_tokens integer NOT NULL,
            duration_ms integer NOT NULL,
            cost_micros bigint NOT NULL,
            currency text NOT NULL,
            outcome text NOT NULL,
            has_server_usage boolean NOT NULL,
            estimated_input_tokens integer,
            CONSTRAINT pk_usage_event PRIMARY KEY (id),
            CONSTRAINT fk_usage_event_namespace_id_namespace
                FOREIGN KEY (namespace_id) REFERENCES namespace (id) ON DELETE RESTRICT,
            CONSTRAINT ck_usage_event_source_valid CHECK (source IN ('job', 'indexing')),
            CONSTRAINT ck_usage_event_source_columns_match CHECK (
                (source = 'job' AND job_id IS NOT NULL AND job_attempt IS NOT NULL
                    AND document_id IS NULL AND document_key IS NULL
                    AND collection_key IS NULL)
                OR (source = 'indexing' AND document_id IS NOT NULL
                    AND document_key IS NOT NULL AND collection_key IS NOT NULL
                    AND job_id IS NULL AND job_attempt IS NULL)
            ),
            CONSTRAINT ck_usage_event_amounts_non_negative CHECK (
                input_tokens >= 0 AND output_tokens >= 0
                AND duration_ms >= 0 AND cost_micros >= 0
            ),
            CONSTRAINT ck_usage_event_job_attempt_positive CHECK (
                job_attempt IS NULL OR job_attempt >= 1
            ),
            CONSTRAINT ck_usage_event_outcome_valid CHECK (
                outcome IN ('succeeded', 'timeout', 'transport_error', 'rate_limited',
                    'server_error', 'rejected', 'malformed_response', 'cancelled', 'error')
            ),
            CONSTRAINT ck_usage_event_estimated_input_tokens_non_negative CHECK (
                estimated_input_tokens IS NULL OR estimated_input_tokens >= 0
            ),
            CONSTRAINT ck_usage_event_estimate_only_without_server_usage CHECK (
                estimated_input_tokens IS NULL OR has_server_usage = false
            ),
            CONSTRAINT ck_usage_event_currency_iso CHECK (currency ~ '^[A-Z]{3}$'),
            CONSTRAINT ck_usage_event_model_non_empty CHECK (model <> ''),
            CONSTRAINT ck_usage_event_role_non_empty CHECK (role <> ''),
            CONSTRAINT ck_usage_event_document_key_non_empty CHECK (
                document_key IS NULL OR document_key <> ''
            ),
            CONSTRAINT ck_usage_event_collection_key_non_empty CHECK (
                collection_key IS NULL OR collection_key <> ''
            )
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_usage_event_namespace_id_job_id "
        "ON usage_event (namespace_id, job_id)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_usage_event_namespace_id_document_id "
        "ON usage_event (namespace_id, document_id)"
    )

    op.execute("ALTER TABLE usage_event ENABLE ROW LEVEL SECURITY")
    op.execute("ALTER TABLE usage_event FORCE ROW LEVEL SECURITY")
    op.execute("DROP POLICY IF EXISTS usage_event_isolation ON usage_event")
    op.execute(
        f"CREATE POLICY usage_event_isolation ON usage_event "
        f"USING ({_NAMESPACE_MATCH}) WITH CHECK ({_NAMESPACE_MATCH})"
    )

    op.execute("GRANT SELECT, INSERT ON usage_event TO qumind_app")


def downgrade() -> None:
    # Dropping a table removes its policies, indexes, and grants.
    op.execute("DROP TABLE IF EXISTS usage_event")
