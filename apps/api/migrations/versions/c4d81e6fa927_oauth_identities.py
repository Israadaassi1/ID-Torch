"""one row per linked GitHub or Google account

Revision ID: c4d81e6fa927
Revises: e5b2f08a6c31
Create Date: 2027-01-01 12:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c4d81e6fa927"
down_revision: str | None = "e5b2f08a6c31"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "oauth_identities",
        sa.Column("provider", sa.String(32), nullable=False),
        sa.Column("subject", sa.String(256), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("provider", "subject"),
    )
    op.create_index(op.f("ix_oauth_identities_user_id"), "oauth_identities", ["user_id"])
    # Nothing stopped two users from holding the same pair. A live account wins,
    # then the oldest; the other one is matched by email at its next sign-in.
    op.execute(
        """
        INSERT INTO oauth_identities (provider, subject, user_id)
        SELECT oauth_provider, oauth_subject, id FROM users
        WHERE oauth_provider IS NOT NULL AND oauth_subject IS NOT NULL
        ORDER BY (deleted_at IS NOT NULL), created_at, id
        ON CONFLICT DO NOTHING
        """
    )
    op.drop_column("users", "oauth_subject")
    op.drop_column("users", "oauth_provider")


def downgrade() -> None:
    op.add_column("users", sa.Column("oauth_provider", sa.String(32), nullable=True))
    op.add_column("users", sa.Column("oauth_subject", sa.String(256), nullable=True))
    # Only one link per user fits: the newest, as a sign-in used to overwrite it.
    op.execute(
        """
        UPDATE users SET oauth_provider = newest.provider, oauth_subject = newest.subject
        FROM (
            SELECT DISTINCT ON (user_id) user_id, provider, subject FROM oauth_identities
            ORDER BY user_id, created_at DESC, provider
        ) AS newest
        WHERE users.id = newest.user_id
        """
    )
    op.drop_table("oauth_identities")
