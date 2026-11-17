"""create job, webhook_delivery, usage_event.job_id FK, sweeper functions

Revision ID: 0008
Revises: 0007
Create Date: 2026-11-17

Spec §6.3, §6.7, §6.13, D17, D18, D20, D28, D29, plan P1-38, B16, A6, C3 (renumbered from
0007 by P1-30b).

* ``job`` and ``webhook_delivery`` are namespaced: ``namespace_id NOT NULL`` (FK ``ON DELETE
  RESTRICT``, per the purge convention), RLS ENABLE + FORCE, and a policy on
  ``NULLIF(current_setting('app.namespace_id', true), '')::uuid`` (fails closed when unset).
  The runtime role gets SELECT, INSERT and column-level UPDATE (no DELETE).
* ``job.client_app_id`` is checked against the namespace (below). ``UNIQUE (client_app_id,
  idempotency_key)`` makes a key unique per client app across its namespaces (A6);
  ``request_fingerprint`` tells a true retry from a conflicting reuse. ``status`` includes the
  internal ``cancelled`` (D17).
* ``webhook_delivery`` links to its job through a composite ``(namespace_id, job_id)`` FK, so
  it can never point into another namespace, and cascades with the job. ``status`` is
  ``pending | succeeded | failed``; ``next_attempt_at`` drives the due-delivery sweeper.
* ``usage_event`` gets the deferred ``job_id`` FK (D20), composite ``(namespace_id, job_id)``
  and ``ON DELETE RESTRICT`` (the ledger outlives nothing: purge deletes usage rows before
  jobs). Indexing rows have ``job_id NULL``, which a composite FK (MATCH SIMPLE) skips.
* Sweepers (B16): narrow ``SECURITY DEFINER`` functions that return only ``(id,
  namespace_id)`` across namespaces, with ``search_path`` pinned and EXECUTE granted to the
  runtime role only. They skip ``purging`` namespaces. Each caller then processes every item in
  its own RLS context. Functions: due ``storage_deletion`` rows (D18), stale ``pending``
  documents with work to do (D28, D29: a stored ``content_hash``, or a current pending
  fetch younger than the expiry horizon), expired current pending fetches (C3: the bounded
  park path, so a fetch is never re-enqueued forever), stale ``queued`` jobs, due webhook
  deliveries.
* ``sweep_stale_queued_jobs(p_queued_older_than, p_running_older_than, p_limit)`` returns both
  ``queued`` jobs not updated since the first horizon (a lost enqueue) and ``running`` jobs
  whose ``started_at`` is older than the second (a lease expired by a crashed worker). The
  caller passes both horizons; the running one is the job timeout plus a grace.
* RLS ruling (spec D31): ``FORCE ROW LEVEL SECURITY`` also binds the function owner, so the
  functions are owned by the dedicated NOLOGIN role ``qumind_sweeper`` (created by the
  bootstrap), which is neither the table owner nor ``BYPASSRLS``. It gets column-level SELECT
  on exactly the columns the function bodies read, plus one policy per scanned table,
  ``sweeper_read FOR SELECT TO qumind_sweeper USING (true)``. Every ``qumind_owner`` and
  ``qumind_app`` session stays bound by RLS; only the 5 functions read across namespaces.
* ``client_app_id`` consistency: ``namespace`` gets ``UNIQUE (client_app_id, id)`` and ``job``
  references ``namespace (client_app_id, id)``, so a job's client app always matches its
  namespace's.
* Runtime grants are minimal: no DELETE on ``job``/``webhook_delivery`` (purge runs as the
  privileged role), and column-level UPDATE on the mutable columns only.
* Indexes: C3 partial ``document_file (namespace_id, updated_at)`` for stale fetches, plus
  partial indexes for the other sweep scans.
"""

# ruff: noqa: S608  # DDL built only from module constants, never input

from collections.abc import Sequence

from alembic import op

revision: str = "0008"
down_revision: str | None = "0007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_NAMESPACE_MATCH = "namespace_id = NULLIF(current_setting('app.namespace_id', true), '')::uuid"
_TABLES = ("job", "webhook_delivery")
# Tables scanned by the sweepers, with the columns their function bodies read (D31).
_SWEEPER_COLUMNS = {
    "namespace": ("id", "status"),
    "storage_deletion": ("id", "namespace_id", "next_attempt_at"),
    "document": ("id", "namespace_id", "status", "content_hash", "updated_at"),
    "document_file": (
        "id",
        "namespace_id",
        "document_id",
        "status",
        "superseded_at",
        "origin",
        "updated_at",
    ),
    "job": ("id", "namespace_id", "status", "started_at", "updated_at"),
    "webhook_delivery": ("id", "namespace_id", "status", "next_attempt_at"),
}
_JOB_UPDATABLE = "status, output, error, attempts, started_at, finished_at, updated_at"
_DELIVERY_UPDATABLE = "attempt, status, response_code, next_attempt_at, updated_at"
_SWEEPER_LIMIT_MAX = 1000
_SWEEPER_READ_TABLES = (
    "namespace",
    "storage_deletion",
    "document",
    "document_file",
    "job",
    "webhook_delivery",
)
_SIGNATURES = (
    "sweep_due_storage_deletions(integer)",
    "sweep_stale_pending_documents(interval, interval, integer)",
    "sweep_expired_pending_fetches(interval, integer)",
    "sweep_stale_queued_jobs(interval, interval, integer)",
    "sweep_due_webhook_deliveries(integer)",
)
_FN_HEAD = (
    "RETURNS TABLE (id uuid, namespace_id uuid) LANGUAGE sql STABLE SECURITY DEFINER "
    "SET search_path = pg_catalog, public, pg_temp AS"
)


def _create_tables() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS job (
            id uuid NOT NULL DEFAULT gen_random_uuid(),
            namespace_id uuid NOT NULL,
            client_app_id uuid NOT NULL,
            pipeline text NOT NULL,
            idempotency_key text NOT NULL,
            request_fingerprint text NOT NULL,
            status text NOT NULL DEFAULT 'queued',
            input jsonb NOT NULL,
            output jsonb,
            error jsonb,
            attempts integer NOT NULL DEFAULT 0,
            started_at timestamptz,
            finished_at timestamptz,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT pk_job PRIMARY KEY (id),
            CONSTRAINT fk_job_namespace_id_namespace
                FOREIGN KEY (namespace_id) REFERENCES namespace (id) ON DELETE RESTRICT,
            CONSTRAINT fk_job_client_app_id_namespace
                FOREIGN KEY (client_app_id, namespace_id)
                REFERENCES namespace (client_app_id, id) ON DELETE RESTRICT,
            CONSTRAINT uq_job_client_app_id_idempotency_key
                UNIQUE (client_app_id, idempotency_key),
            CONSTRAINT uq_job_namespace_id_id UNIQUE (namespace_id, id),
            CONSTRAINT ck_job_status_valid CHECK (
                status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')
            ),
            CONSTRAINT ck_job_pipeline_non_empty CHECK (pipeline <> ''),
            CONSTRAINT ck_job_idempotency_key_non_empty CHECK (idempotency_key <> ''),
            CONSTRAINT ck_job_request_fingerprint_non_empty CHECK (request_fingerprint <> ''),
            CONSTRAINT ck_job_attempts_non_negative CHECK (attempts >= 0)
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_job_namespace_id_status ON job (namespace_id, status)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_job_updated_at_queued ON job (updated_at) "
        "WHERE status = 'queued'"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_job_started_at_running ON job (started_at) "
        "WHERE status = 'running'"
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS webhook_delivery (
            id uuid NOT NULL DEFAULT gen_random_uuid(),
            namespace_id uuid NOT NULL,
            job_id uuid NOT NULL,
            attempt integer NOT NULL DEFAULT 0,
            status text NOT NULL DEFAULT 'pending',
            response_code integer,
            next_attempt_at timestamptz NOT NULL DEFAULT now(),
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT pk_webhook_delivery PRIMARY KEY (id),
            CONSTRAINT fk_webhook_delivery_namespace_id_namespace
                FOREIGN KEY (namespace_id) REFERENCES namespace (id) ON DELETE RESTRICT,
            CONSTRAINT fk_webhook_delivery_namespace_id_job
                FOREIGN KEY (namespace_id, job_id)
                REFERENCES job (namespace_id, id) ON DELETE CASCADE,
            CONSTRAINT ck_webhook_delivery_status_valid
                CHECK (status IN ('pending', 'succeeded', 'failed')),
            CONSTRAINT ck_webhook_delivery_attempt_non_negative CHECK (attempt >= 0),
            CONSTRAINT ck_webhook_delivery_response_code_http
                CHECK (response_code IS NULL OR response_code BETWEEN 100 AND 599)
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_webhook_delivery_namespace_id_job_id "
        "ON webhook_delivery (namespace_id, job_id)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_webhook_delivery_next_attempt_at_pending "
        "ON webhook_delivery (next_attempt_at) WHERE status = 'pending'"
    )
    for table in _TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
        op.execute(f"DROP POLICY IF EXISTS {table}_isolation ON {table}")
        op.execute(
            f"CREATE POLICY {table}_isolation ON {table} "
            f"USING ({_NAMESPACE_MATCH}) WITH CHECK ({_NAMESPACE_MATCH})"
        )
        op.execute(f"REVOKE ALL ON {table} FROM qumind_app")
        op.execute(f"GRANT SELECT, INSERT ON {table} TO qumind_app")
    op.execute(f"GRANT UPDATE ({_JOB_UPDATABLE}) ON job TO qumind_app")
    op.execute(f"GRANT UPDATE ({_DELIVERY_UPDATABLE}) ON webhook_delivery TO qumind_app")


def _create_sweeper_indexes() -> None:
    # C3: stale fetch sweep (and expiry) over document_file.
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_document_file_stale_fetch "
        "ON document_file (namespace_id, updated_at) "
        "WHERE status = 'pending' AND superseded_at IS NULL AND origin = 'fetch'"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_document_updated_at_pending "
        "ON document (updated_at) WHERE status = 'pending'"
    )


def _create_functions() -> None:
    not_purging = "n.status <> 'purging'"
    limit_expr = f"LEAST(GREATEST(p_limit, 0), {_SWEEPER_LIMIT_MAX})"
    op.execute(
        f"""
        CREATE OR REPLACE FUNCTION sweep_due_storage_deletions(p_limit integer)
        {_FN_HEAD} $$
            SELECT s.id, s.namespace_id
            FROM storage_deletion s JOIN namespace n ON n.id = s.namespace_id
            WHERE s.next_attempt_at <= now() AND {not_purging}
            ORDER BY s.next_attempt_at
            LIMIT {limit_expr}
        $$
        """
    )
    op.execute(
        f"""
        CREATE OR REPLACE FUNCTION sweep_stale_pending_documents(
            p_older_than interval, p_expire_after interval, p_limit integer)
        {_FN_HEAD} $$
            SELECT d.id, d.namespace_id
            FROM document d JOIN namespace n ON n.id = d.namespace_id
            WHERE d.status = 'pending' AND {not_purging}
              AND (
                (d.content_hash IS NOT NULL AND d.updated_at < now() - p_older_than)
                OR EXISTS (
                    SELECT 1 FROM document_file f
                    WHERE f.namespace_id = d.namespace_id AND f.document_id = d.id
                      AND f.status = 'pending' AND f.superseded_at IS NULL
                      AND f.origin = 'fetch'
                      AND f.updated_at < now() - p_older_than
                      AND f.updated_at >= now() - p_expire_after
                )
              )
            ORDER BY d.updated_at
            LIMIT {limit_expr}
        $$
        """
    )
    op.execute(
        f"""
        CREATE OR REPLACE FUNCTION sweep_expired_pending_fetches(
            p_expire_after interval, p_limit integer)
        {_FN_HEAD} $$
            SELECT f.id, f.namespace_id
            FROM document_file f JOIN namespace n ON n.id = f.namespace_id
            WHERE f.status = 'pending' AND f.superseded_at IS NULL AND f.origin = 'fetch'
              AND f.updated_at < now() - p_expire_after AND {not_purging}
            ORDER BY f.updated_at
            LIMIT {limit_expr}
        $$
        """
    )
    op.execute(
        f"""
        CREATE OR REPLACE FUNCTION sweep_stale_queued_jobs(
            p_queued_older_than interval, p_running_older_than interval, p_limit integer)
        {_FN_HEAD} $$
            SELECT j.id, j.namespace_id
            FROM job j JOIN namespace n ON n.id = j.namespace_id
            WHERE {not_purging}
              AND (
                (j.status = 'queued' AND j.updated_at < now() - p_queued_older_than)
                OR (j.status = 'running' AND j.started_at < now() - p_running_older_than)
              )
            ORDER BY j.updated_at
            LIMIT {limit_expr}
        $$
        """
    )
    op.execute(
        f"""
        CREATE OR REPLACE FUNCTION sweep_due_webhook_deliveries(p_limit integer)
        {_FN_HEAD} $$
            SELECT w.id, w.namespace_id
            FROM webhook_delivery w JOIN namespace n ON n.id = w.namespace_id
            WHERE w.status = 'pending' AND w.next_attempt_at <= now() AND {not_purging}
            ORDER BY w.next_attempt_at
            LIMIT {limit_expr}
        $$
        """
    )
    for signature in _SIGNATURES:
        # Privileges first: qumind_owner has SET but not INHERIT on qumind_sweeper, so it
        # could not re-grant after the transfer. ALTER OWNER carries the ACL over (D31).
        op.execute(f"REVOKE ALL ON FUNCTION {signature} FROM PUBLIC")
        op.execute(f"GRANT EXECUTE ON FUNCTION {signature} TO qumind_app")
        op.execute(f"ALTER FUNCTION {signature} OWNER TO qumind_sweeper")


def _require_sweeper_role() -> None:
    op.execute(
        """
        DO $$
        BEGIN
            IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'qumind_sweeper') THEN
                RAISE EXCEPTION
                    'role qumind_sweeper is missing: run deploy/sql/bootstrap_roles.sql (spec D31)';
            END IF;
        END
        $$
        """
    )


def _grant_sweeper_read() -> None:
    for table, columns in _SWEEPER_COLUMNS.items():
        op.execute(f"GRANT SELECT ({', '.join(columns)}) ON {table} TO qumind_sweeper")
    for table in _SWEEPER_READ_TABLES:
        op.execute(f"DROP POLICY IF EXISTS sweeper_read ON {table}")
        op.execute(
            f"CREATE POLICY sweeper_read ON {table} FOR SELECT TO qumind_sweeper USING (true)"
        )


def upgrade() -> None:
    _require_sweeper_role()
    op.execute("ALTER TABLE namespace DROP CONSTRAINT IF EXISTS uq_namespace_client_app_id_id")
    op.execute(
        "ALTER TABLE namespace ADD CONSTRAINT uq_namespace_client_app_id_id "
        "UNIQUE (client_app_id, id)"
    )
    _create_tables()
    _create_sweeper_indexes()

    op.execute("ALTER TABLE usage_event DROP CONSTRAINT IF EXISTS fk_usage_event_namespace_id_job")
    op.execute(
        "ALTER TABLE usage_event ADD CONSTRAINT fk_usage_event_namespace_id_job "
        "FOREIGN KEY (namespace_id, job_id) REFERENCES job (namespace_id, id) "
        "ON DELETE RESTRICT"
    )

    _create_functions()
    _grant_sweeper_read()


def downgrade() -> None:
    for signature in _SIGNATURES:
        op.execute(f"DROP FUNCTION IF EXISTS {signature}")
    # Policies on job and webhook_delivery vanish with their tables; the role stays (bootstrap).
    for table in _SWEEPER_READ_TABLES:
        op.execute(f"DROP POLICY IF EXISTS sweeper_read ON {table}")
    for table in ("namespace", "storage_deletion", "document", "document_file"):
        op.execute(f"REVOKE ALL ON {table} FROM qumind_sweeper")
    op.execute("ALTER TABLE usage_event DROP CONSTRAINT IF EXISTS fk_usage_event_namespace_id_job")
    op.execute("DROP INDEX IF EXISTS ix_document_file_stale_fetch")
    op.execute("DROP INDEX IF EXISTS ix_document_updated_at_pending")
    # Dropping a table removes its policies, indexes, and grants. Children first.
    op.execute("DROP TABLE IF EXISTS webhook_delivery")
    op.execute("DROP TABLE IF EXISTS job")
    op.execute("ALTER TABLE namespace DROP CONSTRAINT IF EXISTS uq_namespace_client_app_id_id")
