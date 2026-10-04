"""registry version promotion request

Revision ID: 91242b2f585c
Revises: c9536c9148e1
Create Date: 2026-09-23 18:43:51.774995
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "91242b2f585c"
down_revision: str | None = "c9536c9148e1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # R7.5: a non-admin's request to promote to production, when the
    # project requires one (Project.settings.require_prod_approval).
    op.add_column(
        "registry_versions", sa.Column("promotion_requested_by", sa.Uuid(), nullable=True)
    )
    op.add_column(
        "registry_versions",
        sa.Column("promotion_requested_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_foreign_key(
        "fk_registry_versions_promotion_requested_by_users",
        "registry_versions",
        "users",
        ["promotion_requested_by"],
        ["id"],
        ondelete="SET NULL",
    )


def downgrade() -> None:
    op.drop_constraint(
        "fk_registry_versions_promotion_requested_by_users",
        "registry_versions",
        type_="foreignkey",
    )
    op.drop_column("registry_versions", "promotion_requested_at")
    op.drop_column("registry_versions", "promotion_requested_by")
