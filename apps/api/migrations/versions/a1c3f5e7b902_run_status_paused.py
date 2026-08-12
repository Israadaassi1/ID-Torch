"""run status paused

Revision ID: a1c3f5e7b902
Revises: ec258b9f832b
Create Date: 2026-07-28 00:00:00.000000
"""
from collections.abc import Sequence

from alembic import op

revision: str = 'a1c3f5e7b902'
down_revision: str | None = 'ec258b9f832b'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # FR-7.3: pause (checkpoint + suspend) alongside the existing stop.
    op.execute("ALTER TYPE run_status ADD VALUE IF NOT EXISTS 'paused'")


def downgrade() -> None:
    # Postgres cannot drop a single enum value; downgrading this revision
    # would require rebuilding the type. Not supported (matches project
    # convention: no other migration here implements enum-value removal).
    pass
