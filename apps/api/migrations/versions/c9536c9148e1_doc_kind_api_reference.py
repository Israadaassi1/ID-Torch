"""doc kind api reference

Revision ID: c9536c9148e1
Revises: a1c3f5e7b902
Create Date: 2026-09-23 13:35:52.232386
"""

from collections.abc import Sequence

from alembic import op

revision: str = "c9536c9148e1"
down_revision: str | None = "a1c3f5e7b902"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # R6.5: a fifth, fully deterministic document kind — rendered straight
    # from the running app's own OpenAPI schema, never the LLM.
    op.execute("ALTER TYPE doc_kind ADD VALUE IF NOT EXISTS 'api_reference'")


def downgrade() -> None:
    # Postgres cannot drop a single enum value; not supported (matches the
    # 'paused' run_status precedent — no migration in this project reverses
    # an enum-value addition).
    pass
