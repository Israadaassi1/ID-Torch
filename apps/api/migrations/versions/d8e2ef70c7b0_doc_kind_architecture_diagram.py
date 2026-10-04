"""doc kind architecture diagram

Revision ID: d8e2ef70c7b0
Revises: fa5695c9f1b6
Create Date: 2026-10-01 17:58:38.018783
"""
from collections.abc import Sequence

from alembic import op

revision: str = "d8e2ef70c7b0"
down_revision: str | None = "fa5695c9f1b6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # R6.5: a sixth document kind — rendered straight from each model's own
    # IR as a Mermaid flowchart, never the LLM (see architecture_diagram.py).
    op.execute("ALTER TYPE doc_kind ADD VALUE IF NOT EXISTS 'architecture_diagram'")


def downgrade() -> None:
    # Postgres cannot drop a single enum value; not supported (matches the
    # api_reference doc-kind precedent — no migration in this project
    # reverses an enum-value addition).
    pass
