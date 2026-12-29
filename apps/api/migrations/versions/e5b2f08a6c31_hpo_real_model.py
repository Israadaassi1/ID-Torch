"""hpo sweeps on a real model

Revision ID: e5b2f08a6c31
Revises: a7c3e91d4f20
Create Date: 2026-12-26 12:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "e5b2f08a6c31"
down_revision: str | None = "a7c3e91d4f20"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Both nullable: existing studies tuned the built-in stand-in network (no
    # model version) and existing trials recorded no failure reason.
    op.add_column("hpo_studies", sa.Column("model_version_id", sa.Uuid(), nullable=True))
    op.create_foreign_key(
        "hpo_studies_model_version_id_fkey",
        "hpo_studies",
        "model_versions",
        ["model_version_id"],
        ["id"],
        ondelete="CASCADE",  # as for runs.model_version_id
    )
    op.add_column("hpo_trials", sa.Column("reason", sa.String(500), nullable=True))


def downgrade() -> None:
    op.drop_column("hpo_trials", "reason")
    # Postgres drops the foreign key with its column.
    op.drop_column("hpo_studies", "model_version_id")
