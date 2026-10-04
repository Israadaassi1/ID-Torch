"""layer explainers

Revision ID: d4a8f1c93e77
Revises: 91242b2f585c
Create Date: 2026-09-24 00:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "d4a8f1c93e77"
down_revision: str | None = "91242b2f585c"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # R7.8: persists AI-generated layer explainers (for nn layer types
    # outside curated Appendix A) so a generation survives a restart instead
    # of living only in an in-process dict.
    op.create_table(
        "layer_explainers",
        sa.Column("layer_type", sa.String(length=80), nullable=False),
        sa.Column("purpose", sa.Text(), nullable=False),
        sa.Column("operation", sa.Text(), nullable=False),
        sa.Column("operation_latex", sa.Text(), nullable=True),
        sa.Column("computational_cost", sa.Text(), nullable=False),
        sa.Column("alternatives", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("best_practices", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False
        ),
        sa.PrimaryKeyConstraint("layer_type"),
    )


def downgrade() -> None:
    op.drop_table("layer_explainers")
