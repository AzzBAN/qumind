"""enable extensions

Revision ID: 0001
Revises:
Create Date: 2026-11-15
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # The extension is created by the superuser bootstrap (deploy/sql/bootstrap_roles.sql);
    # this is a no-op there and documents the dependency.
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")


def downgrade() -> None:
    # Intentional no-op: pgvector is not a trusted extension and is owned by the superuser
    # bootstrap, so dropping it is outside qumind_owner's privileges (and would destroy
    # vector data in other schemas' objects). Nothing else to undo in this revision.
    pass
