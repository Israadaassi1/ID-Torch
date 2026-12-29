"""deployment build mar key

Revision ID: a7c3e91d4f20
Revises: b1f4a9c27e55
Create Date: 2026-11-21 15:10:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "a7c3e91d4f20"
down_revision: str | None = "b1f4a9c27e55"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # R3.3: the TorchServe model archive, stored per build beside the
    # TorchScript/ONNX exports and the self-host bundle. Nullable because
    # every build that already exists predates it — and because a build
    # whose TorchScript export failed has no archive to point at either.
    op.add_column("deployment_builds", sa.Column("mar_key", sa.String(600), nullable=True))


def downgrade() -> None:
    op.drop_column("deployment_builds", "mar_key")
