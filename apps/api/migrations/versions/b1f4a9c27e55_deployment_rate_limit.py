"""deployment rate limit

Revision ID: b1f4a9c27e55
Revises: d8e2ef70c7b0
Create Date: 2026-10-03 00:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "b1f4a9c27e55"
down_revision: str | None = "d8e2ef70c7b0"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # R3.5: a per-deployment cap on serving traffic, independent of the
    # platform-wide rate limiter (which buckets by caller identity, not by
    # deployment). NULL means no deployment-specific cap.
    op.add_column(
        "deployments", sa.Column("rate_limit_per_minute", sa.Integer(), nullable=True)
    )


def downgrade() -> None:
    op.drop_column("deployments", "rate_limit_per_minute")
