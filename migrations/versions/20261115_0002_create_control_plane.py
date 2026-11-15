"""create control plane: client_app, api_key, namespace

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-15

Spec §6.3, plan B13-B15, D17, D24.

* ``client_app`` / ``api_key``: no RLS; the runtime role gets SELECT only.
* ``namespace``: RLS ENABLE + FORCE. The runtime role gets SELECT, INSERT, and UPDATE on
  ``status`` / ``frozen_at`` only (UPDATE is needed for ``SELECT ... FOR SHARE``, the D17
  write fence, and the column list stops anything from moving a namespace between client
  apps). No DELETE: purge runs as the owner role.

Policies are split per command so INSERT is stricter than SELECT/UPDATE: a new namespace
must be created under a client-app context (``client_app_id`` matches). The D24
``id = app.namespace_id`` branch applies only to SELECT/UPDATE, so a namespace-only context
(workers) cannot mint rows that claim an arbitrary ``client_app_id``.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_BY_CLIENT_APP = "client_app_id = NULLIF(current_setting('app.client_app_id', true), '')::uuid"
_BY_NAMESPACE = "id = NULLIF(current_setting('app.namespace_id', true), '')::uuid"
_VISIBLE = f"({_BY_CLIENT_APP} OR {_BY_NAMESPACE})"


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS client_app (
            id uuid NOT NULL DEFAULT gen_random_uuid(),
            created_at timestamptz NOT NULL DEFAULT now(),
            name text NOT NULL,
            webhook_url text,
            webhook_secret bytea,
            CONSTRAINT pk_client_app PRIMARY KEY (id)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS api_key (
            id uuid NOT NULL DEFAULT gen_random_uuid(),
            created_at timestamptz NOT NULL DEFAULT now(),
            client_app_id uuid NOT NULL,
            key_hash bytea NOT NULL,
            key_prefix text NOT NULL,
            label text,
            revoked_at timestamptz,
            CONSTRAINT pk_api_key PRIMARY KEY (id),
            CONSTRAINT fk_api_key_client_app_id_client_app
                FOREIGN KEY (client_app_id) REFERENCES client_app (id) ON DELETE CASCADE
        )
        """
    )
    op.execute("CREATE UNIQUE INDEX IF NOT EXISTS uq_api_key_key_hash ON api_key (key_hash)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_api_key_client_app_id ON api_key (client_app_id)")
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS namespace (
            id uuid NOT NULL DEFAULT gen_random_uuid(),
            created_at timestamptz NOT NULL DEFAULT now(),
            client_app_id uuid NOT NULL,
            external_key varchar(255) NOT NULL,
            status varchar(16) NOT NULL DEFAULT 'active',
            frozen_at timestamptz,
            CONSTRAINT pk_namespace PRIMARY KEY (id),
            CONSTRAINT fk_namespace_client_app_id_client_app
                FOREIGN KEY (client_app_id) REFERENCES client_app (id) ON DELETE RESTRICT,
            CONSTRAINT uq_namespace_client_app_external UNIQUE (client_app_id, external_key),
            CONSTRAINT ck_namespace_status_valid
                CHECK (status IN ('active', 'frozen', 'purging'))
        )
        """
    )

    op.execute("ALTER TABLE namespace ENABLE ROW LEVEL SECURITY")
    op.execute("ALTER TABLE namespace FORCE ROW LEVEL SECURITY")
    for policy in ("namespace_select", "namespace_insert", "namespace_update"):
        op.execute(f"DROP POLICY IF EXISTS {policy} ON namespace")
    op.execute(f"CREATE POLICY namespace_select ON namespace FOR SELECT USING {_VISIBLE}")
    op.execute(
        f"CREATE POLICY namespace_insert ON namespace FOR INSERT WITH CHECK ({_BY_CLIENT_APP})"
    )
    op.execute(
        f"CREATE POLICY namespace_update ON namespace FOR UPDATE "
        f"USING {_VISIBLE} WITH CHECK {_VISIBLE}"
    )

    # Default privileges give the app role no table DML: every grant is explicit.
    op.execute("GRANT SELECT ON client_app, api_key TO qumind_app")
    op.execute("GRANT SELECT, INSERT ON namespace TO qumind_app")
    op.execute("GRANT UPDATE (status, frozen_at) ON namespace TO qumind_app")


def downgrade() -> None:
    # Dropping a table removes its policies, indexes, and grants.
    op.execute("DROP TABLE IF EXISTS namespace")
    op.execute("DROP TABLE IF EXISTS api_key")
    op.execute("DROP TABLE IF EXISTS client_app")
