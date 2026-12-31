"""add extracted pages and processing error message

Revision ID: b7c41e9a2d10
Revises: 641b282d9af1
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "b7c41e9a2d10"
down_revision: str | Sequence[str] | None = "641b282d9af1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("error_message", sa.Text(), nullable=True))
    op.add_column(
        "document_versions",
        sa.Column("pages", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("document_versions", "pages")
    op.drop_column("documents", "error_message")
