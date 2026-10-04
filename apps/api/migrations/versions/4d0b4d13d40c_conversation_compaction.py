"""conversation compaction

Revision ID: 4d0b4d13d40c
Revises: c2a6f8e91b34
Create Date: 2026-09-30 14:36:08.034193
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = '4d0b4d13d40c'
down_revision: str | None = 'c2a6f8e91b34'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # FR-2.8: server-side conversation compaction. No FK on
    # compacted_through_id — messages are never deleted, so this is just an
    # opaque, always-valid cutoff marker over uuid7's monotonic ids.
    op.add_column("conversations", sa.Column("compacted_summary", sa.Text(), nullable=True))
    op.add_column(
        "conversations", sa.Column("compacted_through_id", sa.Uuid(), nullable=True)
    )


def downgrade() -> None:
    op.drop_column("conversations", "compacted_through_id")
    op.drop_column("conversations", "compacted_summary")
