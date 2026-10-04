"""document pinned sections

Revision ID: c2a6f8e91b34
Revises: d4a8f1c93e77
Create Date: 2026-09-27 00:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "c2a6f8e91b34"
down_revision: str | None = "d4a8f1c93e77"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # R6.6: H2 section headings a user pinned so regeneration can't clobber
    # them. Backfilled to [] for every existing row — nothing was pinned
    # before this existed.
    op.add_column(
        "documents",
        sa.Column(
            "pinned_sections",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default="[]",
        ),
    )


def downgrade() -> None:
    op.drop_column("documents", "pinned_sections")
